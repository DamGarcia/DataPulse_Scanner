"""
Defines the abstract validation contract implemented by all DataPulse
checks.

Architectural Role:
    - Serves as the primary strategy contract for validation checks.
    - Establishes a consistent three-stage validation lifecycle.
    - Enables the execution framework to orchestrate checks without
      knowledge of individual validation implementations.

Lifecycle:
    1. pre_check()
       Validate structural and runtime prerequisites.

    2. execute()
       Perform validation logic and produce a CheckResult.

    3. post_check()
       Enrich or transform results before publication.

Relationship:
    This contract is implemented by concrete validation checks and
    consumed by the lifecycle runner responsible for orchestration,
    telemetry, auditing, and error handling.

Key Dependencies:
    - ExecutionContext
    - CheckResult
    - Severity
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.datapulse.core.models.common import Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.runtime_execution_context import ExecutionContext


class BaseCheck(ABC):
    """
    Abstract contract for DataPulse validation checks.

    Responsibilities:
        - Define the validation lifecycle interface.
        - Provide immutable check metadata.
        - Establish a consistent execution model across all
          validation implementations.

    Implementations:
        Concrete checks inherit from this contract and supply
        domain-specific validation behavior.

    Design Considerations:
        - Validation logic belongs in implementations.
        - Execution orchestration belongs to the lifecycle runner.
        - Logging, auditing, and telemetry should be handled by
          framework components rather than individual checks whenever
          possible.
    """

    def __init__(self, name: str, severity: Severity) -> None:
        """
        Initialize check metadata.

        Args:
            name:
                Human-readable identifier used for reporting,
                logging, and audit records.

            severity:
                Business impact classification associated with
                validation failures.

        Raises:
            ValueError:
                Raised when the name is empty or contains only
                whitespace.

            TypeError:
                Raised when severity is not a Severity instance.
        """
        if not name or not name.strip():
            raise ValueError("Check name cannot be empty.")

        if not isinstance(severity, Severity):
            raise TypeError("severity must be a Severity value.")

        self._name = name.strip()
        self._severity = severity
        self._logger = logging.getLogger(self.__class__.__name__)

    @property
    def name(self) -> str:
        """
        Returns the logical name of the check.

        The name is treated as immutable after construction to
        preserve consistency across logging, telemetry, and audit
        records.
        """
        return self._name

    @property
    def severity(self) -> Severity:
        """
        Returns the business severity assigned to the check.

        Severity communicates the impact of a validation failure and
        is intended to remain stable throughout execution.
        """
        return self._severity

    @property
    def logger(self) -> logging.Logger:
        """
        Provides a logger for derived implementations.

        Implementations should avoid logging sensitive data values,
        credentials, connection details, or protected business data.
        """
        return self._logger

    @abstractmethod
    def pre_check(self, context: ExecutionContext) -> None:
        """
        Validate execution prerequisites.

        This stage verifies that all required datasets, views,
        columns, configuration, and runtime dependencies are
        available before validation execution begins.

        Implementations should keep this phase lightweight and
        avoid performing expensive analytical computations.

        Args:
            context:
                Runtime execution state supplied by the framework.

        Raises:
            Exception:
                Implementations may raise domain-specific validation
                exceptions when prerequisites are not satisfied.
        """
        raise NotImplementedError

    @abstractmethod
    def execute(self, context: ExecutionContext) -> CheckResult:
        """
        Execute validation logic.

        This method performs the primary validation operation and
        produces a CheckResult describing the outcome.

        Business Rules:
            - Called only after successful completion of pre_check().
            - Should contain validation logic only.
            - Should not perform orchestration responsibilities.

        Args:
            context:
                Runtime execution state supplied by the framework.

        Returns:
            CheckResult containing validation outcome details.

        Raises:
            Exception:
                Implementations may raise domain-specific execution
                exceptions when processing cannot be completed.
        """
        raise NotImplementedError

    def post_check(
        self,
        context: ExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        """
        Enrich the validation result before publication.

        This hook allows implementations to attach diagnostics,
        supplemental metadata, or derived information after
        execution completes.

        The default implementation returns the original result
        unchanged.

        Args:
            context:
                Runtime execution state.

            result:
                Validation result produced by execute().

        Returns:
            The original or enriched CheckResult.
        """
        return result