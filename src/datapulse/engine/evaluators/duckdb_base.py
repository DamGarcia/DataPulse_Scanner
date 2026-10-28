"""Base interfaces and execution wrappers for DuckDB-powered SQL evaluators."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult


class BaseSqlEvaluator(ABC):
    """Abstract base class managing execution timing and error capture for SQL checks."""

    check_name: str
    check_type: str

    @abstractmethod
    def run_sql_check(
        self,
        context: QualityGateExecutionContext,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Core SQL check logic returning status, reason_code, message, and metrics."""
        raise NotImplementedError

    def evaluate(
        self,
        context: QualityGateExecutionContext,
        severity: Severity = Severity.CRITICAL,
        **kwargs: Any,
    ) -> CheckResult:
        """Executes the SQL check wrapped with timing and safety boundaries."""
        start_time: float = time.perf_counter()

        try:
            status, reason, message, metrics = self.run_sql_check(context, **kwargs)
        except Exception as exc:
            elapsed_ms: int = int(round((time.perf_counter() - start_time) * 1000))
            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"SQL Evaluator execution failed: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=elapsed_ms,
            )

        elapsed_ms = int(round((time.perf_counter() - start_time) * 1000))
        return CheckResult(
            check_name=self.check_name,
            check_type=self.check_type,
            severity=severity,
            status=status,
            reason_code=reason,
            message=message,
            metrics=metrics,
            duration_ms=elapsed_ms,
        )
