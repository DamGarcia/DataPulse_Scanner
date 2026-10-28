"""Base interfaces and execution wrappers for DataPulse engine evaluators."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import pandas as pd
from datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from datapulse.core.models.results import CheckResult


class BaseEvaluator(ABC):
    """Abstract base class providing standard execution timing and error capture."""

    check_name: str
    check_type: str

    @abstractmethod
    def run_check(
        self,
        df: pd.DataFrame,
        column: str,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode, str, Dict[str, Any]]:
        """Core evaluation logic returning status, reason, message, and metrics."""
        raise NotImplementedError

    def evaluate(
        self,
        df: pd.DataFrame,
        column: str,
        severity: Severity = Severity.HIGH,
        **kwargs: Any,
    ) -> CheckResult:
        """Executes evaluation wrapped with execution timing and safety boundary."""
        start_time = time.perf_counter()

        if column not in df.columns:
            elapsed = (time.perf_counter() - start_time) * 1000
            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.DATASET_ERROR,
                message=f"Target column '{column}' does not exist in dataset.",
                metrics={"row_count": len(df)},
                duration_ms=round(elapsed, 2),
            )

        try:
            status, reason, message, metrics = self.run_check(df, column, **kwargs)
        except Exception as exc:
            elapsed = (time.perf_counter() - start_time) * 1000
            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.DATASET_ERROR,
                message=f"Evaluator raised unhandled exception: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=round(elapsed, 2),
            )

        elapsed = (time.perf_counter() - start_time) * 1000
        return CheckResult(
            check_name=self.check_name,
            check_type=self.check_type,
            severity=severity,
            status=status,
            reason_code=reason,
            message=message,
            metrics=metrics,
            duration_ms=round(elapsed, 2),
        )
