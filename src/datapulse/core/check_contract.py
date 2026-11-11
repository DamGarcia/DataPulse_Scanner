"""Defines the unified BaseCheck abstract contract combining three-stage lifecycle
orchestration, controlled execution boundaries, timing instrumentation, and
normalized exception handling into a single module of responsibility.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.results import CheckResult
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext


class BaseCheck(ABC):
    """Unified abstract contract for all DataPulse validation checks."""

    def __init__(
        self,
        name: str,  # Human-readable identifier for reporting and audit records
        severity: Severity,  # Business impact classification for failures
    ) -> None:
        """Initialize and validate check metadata constraints."""
        if not name or not name.strip():
            # Enforce non-empty identifiers to maintain reliable audit logs
            raise ValueError("Check name cannot be empty.")

        if not isinstance(severity, Severity):
            # Guarantee type safety for severity levels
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

    @abstractmethod
    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """Validate execution prerequisites (e.g., column presence in catalog)."""
        raise NotImplementedError

    @abstractmethod
    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Execute core validation logic and return raw status tuples."""
        raise NotImplementedError

    def post_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
        result: CheckResult,  # Canonical validation result produced by evaluate()
    ) -> CheckResult:
        """Enrich the validation result before publication."""
        return result

    def evaluate(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> CheckResult:
        """Execute the complete check lifecycle within a controlled execution boundary.

        Centralizes exception normalization across pre_check, run_check, and post_check,
        ensuring all failures map safely to canonical CheckResult statuses.
        """
        # Start high-precision performance timer for SLA and telemetry tracking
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

        # Construct initial canonical result object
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
