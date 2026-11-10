"""
This module defines the evaluator contract used by DataPulse validation checks
and provides a standardized execution wrapper for all evaluator implementations.

Architectural Role:
- Defines the strategy interface implemented by concrete evaluators.
- Centralizes execution timing and result construction.
- Establishes a consistent error-handling boundary between evaluation logic and
  result reporting.
- Prevents unexpected evaluator failures from propagating beyond the validation
  pipeline.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from datapulse.core.models.results import CheckResult


class BaseEvaluator(ABC):
    """
    Base contract for DataPulse validation evaluators.

    Concrete implementations encapsulate the business logic for a specific
    validation rule while this base class provides a consistent execution model.

    Responsibilities:
    - Define the evaluator interface.
    - Measure execution duration.
    - Validate common preconditions.
    - Normalize unexpected failures into CheckResult instances.
    - Ensure consistent result metadata across all evaluators.

    Implementations are expected to be stateless and safe for reuse across
    multiple evaluation requests.
    """

    check_name: str
    check_type: str

    @abstractmethod
    def run_check(
        self,
        df: pd.DataFrame,  # Dataset being evaluated
        column: str,  # Target column for the validation rule
        **kwargs: Any,  # Evaluator-specific config and runtime params
    ) -> tuple[CheckStatus, ReasonCode, str, dict[str, Any]]:
        """
        Execute evaluator-specific validation logic.

        Returns:
            Tuple containing:
            - Check status
            - Reason code
            - Human-readable result message
            - Metrics dictionary for diagnostics and reporting

        Notes:
            Implementations should return structured results
            rather than raising exceptions for expected validation outcomes.
            Exceptions should be reserved for truly unexpected execution failures.
        """
        raise NotImplementedError

    def evaluate(
        self,
        df: pd.DataFrame,  # Dataset being evaluated
        column: str,  # Target column for the validation rule
        severity: Severity = Severity.WARNING,  # Severity assigned to the resulting check
        **kwargs: Any,  # Evaluator-specific config passed through to run_check()
    ) -> CheckResult:
        """
        Execute a validation check within a controlled execution boundary.

        This wrapper provides:
        - Execution timing
        - Common input validation
        - Standardized error handling
        - Consistent result construction

        Returns:
            A fully populated CheckResult instance representing either the
            evaluation outcome or a normalized execution failure.
        """
        start_time = time.perf_counter()

        if column not in df.columns:
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.DATASET_NOT_FOUND,
                message=f"Target column '{column}' does not exist in dataset.",
                metrics={"row_count": len(df)},
                duration_ms=round(elapsed_ms),
            )

        try:
            status, reason, message, metrics = self.run_check(
                df,
                column,
                **kwargs,
            )
        except (
            ArithmeticError,
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Avoid exposing raw exception text because it may contain
            # sensitive dataset values, configuration details, SQL fragments,
            # file paths, or other implementation-specific information.
            return CheckResult(
                check_name=self.check_name,
                check_type=self.check_type,
                severity=severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message="Evaluator execution failed due to an unexpected internal error.",
                metrics={
                    "exception_type": type(exc).__name__,
                },
                duration_ms=round(elapsed_ms),
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return CheckResult(
            check_name=self.check_name,
            check_type=self.check_type,
            severity=severity,
            status=status,
            reason_code=reason,
            message=message,
            metrics=metrics,
            duration_ms=round(elapsed_ms),
        )
