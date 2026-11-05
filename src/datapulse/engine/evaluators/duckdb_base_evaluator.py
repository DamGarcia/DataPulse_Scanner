"""
Provides the common execution contract for DuckDB-backed quality gate
evaluators.

Architectural Role:
- Defines the interface implemented by SQL-based validation checks.
- Centralizes execution timing and exception handling.
- Produces a consistent CheckResult contract across evaluator implementations.
- Separates evaluator-specific validation logic from framework concerns.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from datapulse.engine.runtime_execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult

logger = logging.getLogger(__name__)


class BaseSqlEvaluator(ABC):
    """
    Base contract for DuckDB-powered quality gate evaluators.

    Responsibilities:
    - Define the evaluator execution interface.
    - Measure execution duration consistently.
    - Convert unexpected runtime failures into standardized error results.
    - Ensure all evaluators return a uniform CheckResult structure.

    Subclasses should focus exclusively on check-specific SQL execution and
    outcome determination through `run_sql_check()`.
    """

    check_name: str
    check_type: str

    @abstractmethod
    def run_sql_check(
        self,
        context: QualityGateExecutionContext,  # Execution context containing runtime dependencies, config, and data access resources
        **kwargs: Any,  # Optional evaluator-specific params
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Execute evaluator-specific SQL validation logic.

        Returns:
            A tuple containing:
            - CheckStatus:
                Final evaluation status.
            - ReasonCode | None:
                Optional classification describing the outcome.
            - str:
                Human-readable evaluation message.
            - dict[str, Any]:
                Metrics and diagnostic information produced by the check.

        Raises:
            Exception:
                Implementations may raise exceptions encountered during
                execution. The framework-level evaluation wrapper converts
                unexpected failures into standardized error results.
        """
        raise NotImplementedError

    def evaluate(
        self,
        context: QualityGateExecutionContext,  # Execution context supplied to the evaluator
        severity: Severity = Severity.CRITICAL,  # Severity level associated with the resulting check outcome
        **kwargs: Any,  # Optional evaluator-specific params
    ) -> CheckResult:
        """
        Execute the SQL evaluator and return a normalized result.

        This method acts as the framework-controlled execution boundary for
        all SQL evaluators. It captures execution duration and converts
        unexpected exceptions into a standardized error response so that a
        single evaluator failure cannot disrupt broader quality gate
        processing.

        Returns:
            A populated CheckResult containing evaluation status, metadata,
            metrics, and execution duration.
        """
        execution_start_time = time.perf_counter()

        try:
            (
                status,
                reason_code,
                message,
                metrics,
            ) = self.run_sql_check(context, **kwargs)

        except Exception as exc:
            execution_duration_ms = int(
                round((time.perf_counter() - execution_start_time) * 1000)
            )

            logger.exception(
                "SQL evaluator execution failed.",
                extra={
                    "check_name": self.check_name,
                    "check_type": self.check_type,
                    "severity": severity.value,
                    "exception_type": type(exc).__name__,
                    "duration_ms": execution_duration_ms,
                },
            )

            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=(
                    "SQL evaluator execution failed due to an internal "
                    "processing error."
                ),
                metrics={
                    "exception_type": type(exc).__name__,
                },
                duration_ms=execution_duration_ms,
            )

        execution_duration_ms = int(
            round((time.perf_counter() - execution_start_time) * 1000)
        )

        return CheckResult(
            check_name=self.check_name,
            check_type=self.check_type,
            severity=severity,
            status=status,
            reason_code=reason_code,
            message=message,
            metrics=metrics,
            duration_ms=execution_duration_ms,
        )
