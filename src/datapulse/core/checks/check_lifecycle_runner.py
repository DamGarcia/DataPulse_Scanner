"""
Check Lifecycle Runner

Orchestrates execution of DataPulse validation checks by enforcing
the framework lifecycle contract:

    pre_check() -> execute() -> post_check()

Architectural Role:
    - Application orchestration component
    - Owns lifecycle sequencing
    - Centralizes logging and telemetry
    - Standardizes exception handling
    - Provides audit-friendly execution metadata

Responsibilities:
    - Execute checks consistently
    - Measure execution duration
    - Capture execution outcomes
    - Prevent individual checks from implementing
      framework-level concerns

Relationship:
    - Consumes BaseCheck implementations
    - Operates on ExecutionContext instances
    - Produces CheckResult instances

Design Rationale:
    Validation implementations should focus exclusively on
    business rules and data quality logic. Operational concerns
    such as timing, logging, auditing, and error management are
    owned by this runner.
"""

from __future__ import annotations

import logging
from time import perf_counter

from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.runtime_execution_context import ExecutionContext

from .check_contract import BaseCheck


class CheckLifecycleRunner:
    """
    Executes validation checks according to the framework lifecycle.

    This class serves as the single orchestration point for all
    validation execution behavior. Centralizing execution logic
    ensures that every check receives identical treatment with
    respect to logging, timing, and failure handling.

    Benefits:
        - Consistent execution behavior
        - Simplified validation implementations
        - Improved observability
        - Easier regulatory auditing
        - Future support for telemetry and metrics publishing
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        """
        Initialize the lifecycle runner.

        Args:
            logger:
                Optional application logger. If omitted, a module
                logger is created automatically.
        """
        self._logger = logger or logging.getLogger(self.__class__.__name__)

    def run(
        self,
        check: BaseCheck,   # Validation implementation to execute
        context: ExecutionContext,  # Runtime execution context
    ) -> CheckResult:
        """
        Execute a validation check through its complete lifecycle.

        Execution Order:
            1. pre_check()
            2. execute()
            3. post_check()

        Business Rules:
            - execute() is never called if pre_check() fails.
            - post_check() is never called if execute() fails.
            - All execution outcomes are logged.
            - Execution duration is always captured.

        Returns:
            CheckResult produced by the validation lifecycle.

        Raises:
            Exception:
                Re-raises exceptions from validation logic after
                execution details have been logged.
        """
        start_time = perf_counter()

        self._logger.info(
            "Starting validation check '%s' [severity=%s]",
            check.name,
            check.severity.name,
        )

        try:
            check.pre_check(context)

            result = check.execute(context)

            result = check.post_check(context, result)

            duration_ms = round(
                (perf_counter() - start_time) * 1000,
                2,
            )

            self._logger.info(
                (
                    "Completed validation check '%s' "
                    "in %.2f ms"
                ),
                check.name,
                duration_ms,
            )

            return result

        except Exception:
            duration_ms = round(
                (perf_counter() - start_time) * 1000,
                2,
            )

            self._logger.exception(
                (
                    "Validation check '%s' failed "
                    "after %.2f ms"
                ),
                check.name,
                duration_ms,
            )

            raise