"""
Check Exceptions

Defines the exception hierarchy used throughout the DataPulse
validation framework.

Architectural Role:
    - Establishes a common failure contract for validation
      execution.
    - Enables consistent error handling within the lifecycle
      runner.
    - Separates validation failures from framework and
      infrastructure failures.

Design Principles:
    - Exceptions should communicate intent, not implementation.
    - User-facing messages should avoid exposing sensitive
      dataset details, SQL statements, credentials, or
      infrastructure information.
    - Detailed diagnostics should be captured through logging
      and telemetry rather than exception text.

Relationship:
    - Raised by BaseCheck implementations.
    - Consumed by CheckLifecycleRunner.
    - Used by telemetry, auditing, and reporting components
      to classify execution outcomes.
"""

from __future__ import annotations

from typing import Any


class CheckError(Exception):
    """
    Base exception for all DataPulse validation failures.

    This exception serves as the root of the validation
    exception hierarchy and enables framework-level handling
    without requiring knowledge of specific failure types.

    Attributes:
        message:
            Human-readable description of the failure.

        details:
            Optional structured diagnostic information intended
            for logging, telemetry, or troubleshooting.
    """

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        return self.message


class CheckValidationError(CheckError):
    """
    Raised when execution prerequisites are not satisfied.

    Validation errors occur before business validation logic
    begins and indicate that the check cannot be executed
    safely.

    Common Examples:
        - Missing columns
        - Missing datasets
        - Missing views
        - Invalid configuration
        - Invalid execution context

    Lifecycle Impact:
        When raised from pre_check(), execution should stop
        immediately and execute() should not be invoked.
    """


class CheckExecutionError(CheckError):
    """
    Raised when validation processing fails during execution.

    These failures occur after prerequisite validation has
    completed successfully.

    Common Examples:
        - Query execution failures
        - Calculation errors
        - Unexpected processing conditions
        - Data access failures

    Lifecycle Impact:
        Indicates an unsuccessful validation execution rather
        than a prerequisite failure.
    """


class CheckTimeoutError(CheckExecutionError):
    """
    Raised when validation exceeds an allowed execution window.

    This exception enables the framework to distinguish between
    functional failures and operational performance issues.
    """


class CheckConfigurationError(CheckError):
    """
    Raised when a check has been configured incorrectly.

    Examples:
        - Missing required parameters
        - Invalid threshold values
        - Unsupported configuration combinations

    These errors are typically discovered during application
    startup, registration, or pre-check validation.
    """


class CheckResultError(CheckError):
    """
    Raised when a validation produces an invalid or incomplete
    result.

    This exception protects framework integrity by ensuring that
    all checks return results that satisfy the expected contract.
    """


class CheckRegistrationError(CheckError):
    """
    Raised when a validation check cannot be registered with the
    framework.

    Examples:
        - Duplicate check names
        - Invalid metadata
        - Unsupported implementations

    Typically encountered during framework initialization rather
    than runtime execution.
    """