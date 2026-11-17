"""Defines the unified BaseCheck abstract contract combining three-stage lifecycle
orchestration, polymorphic spec instantiation, controlled execution boundaries,
timing instrumentation, and normalized exception handling.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self

from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, PluginCheckSpec

if TYPE_CHECKING:
    pass


class BaseCheck(ABC):
    """Unified abstract contract for all DataPulse validation checks."""

    # Prevent untyped plugin `params` dicts from colliding with core audit identity fields
    _RESERVED_PLUGIN_KEYS: frozenset[str] = frozenset({"name", "severity"})

    def __init__(
        self,
        name: str,  # Human-readable identifier for reporting and audit records
        severity: Severity,  # Business impact classification for failures
    ) -> None:
        """Initialize and validate check metadata constraints."""
        if not name or not name.strip():
            raise ValueError("Check name cannot be empty.")

        if not isinstance(severity, Severity):
            raise TypeError("severity must be a Severity value.")

        self._name = name.strip()
        self._severity = severity
        self._logger = logging.getLogger(self.__class__.__name__)

    @property
    def name(self) -> str:
        """Returns the logical name of the check."""
        return self._name

    @property
    def severity(self) -> Severity:
        """Returns the business severity assigned to the check."""
        return self._severity

    @property
    def logger(self) -> logging.Logger:
        """Provides a logger for derived implementations."""
        return self._logger

    @classmethod
    def from_spec(
        cls,
        spec: CheckSpec,
        **runtime_deps: Any,
    ) -> Self:
        """Construct a check instance from a declarative CheckSpec.

        Default behavior:
            Unpacks `PluginCheckSpec.params` directly into `cls(...)` so third-party
            plugins only need to subclass `BaseCheck` and implement `pre_check` / `run_check`.
            Built-in checks override this method to bind strongly typed spec models
            (e.g., `NotNullCheckSpec`, `DriftCheckSpec`) and `runtime_deps`.
        """
        if not isinstance(spec, PluginCheckSpec):
            raise TypeError(
                f"{cls.__name__} uses the default PluginCheckSpec loader and cannot "
                f"instantiate from {type(spec).__name__}. Override `from_spec` for built-in specs."
            )

        collisions = cls._RESERVED_PLUGIN_KEYS & spec.params.keys()
        if collisions:
            raise ValueError(
                f"Plugin check {spec.name!r} params use reserved keys: "
                f"{sorted(collisions)}"
            )

        return cls(
            name=spec.name,
            severity=spec.severity,
            **spec.params,
        )

    @abstractmethod
    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """Validate execution prerequisites (e.g., column presence in catalog)."""
        raise NotImplementedError

    @abstractmethod
    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Execute core validation logic and return raw status tuples."""
        raise NotImplementedError

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        """Enrich the validation result before publication."""
        return result

    def evaluate(
        self,
        context: QualityGateExecutionContext,
    ) -> CheckResult:
        """Execute the complete check lifecycle within a controlled execution boundary."""
        start_time = time.perf_counter()

        # Stage 1: Prerequisite validation
        try:
            self.pre_check(context)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            is_structural = (
                isinstance(exc, (ValueError, KeyError)) or "column" in str(exc).lower()
            )
            return CheckResult(
                check_name=self._name,
                check_type=self.__class__.__name__,
                severity=self._severity,
                status=CheckStatus.FAILED if is_structural else CheckStatus.ERROR,
                reason_code=ReasonCode.COLUMN_MISSING
                if is_structural
                else ReasonCode.DATASET_NOT_FOUND,
                message=f"Prerequisite check failed: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=round(elapsed_ms),
            )

        # Stage 2: Core validation execution
        try:
            status, reason_code, message, metrics = self.run_check(context)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return CheckResult(
                check_name=self._name,
                check_type=self.__class__.__name__,
                severity=self._severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"Check execution failed due to an internal error: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=round(elapsed_ms),
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        initial_result = CheckResult(
            check_name=self._name,
            check_type=self.__class__.__name__,
            severity=self._severity,
            status=status,
            reason_code=reason_code,
            message=message,
            metrics=metrics,
            duration_ms=round(elapsed_ms),
        )

        # Stage 3: Post-check enrichment hook with consistent exception handling
        try:
            return self.post_check(context, initial_result)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return CheckResult(
                check_name=self._name,
                check_type=self.__class__.__name__,
                severity=self._severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"Post-check enrichment failed due to an internal error: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=round(elapsed_ms),
            )
