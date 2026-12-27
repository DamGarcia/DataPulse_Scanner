"""Unit tests for the DataPulse validation exception hierarchy.

Verifies:
    - Base exception construction and diagnostic metadata.
    - String representation and standard exception compatibility.
    - Exception inheritance and specialization contracts.
    - Structured diagnostic information preservation.
    - Consistent handling through the CheckError base class.
"""

from __future__ import annotations

from typing import Any

import pytest

from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckError,
    CheckExecutionError,
    CheckRegistrationError,
    CheckResultError,
    CheckTimeoutError,
    CheckValidationError,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class TestCheckError:
    """Tests for the root validation exception."""

    def test_constructs_valid_exception(self) -> None:
        error = CheckError("Validation failed")

        assert error.message == "Validation failed"
        assert error.details == {}

    def test_string_representation_returns_message(self) -> None:
        error = CheckError("Validation failed")

        assert str(error) == "Validation failed"

    def test_preserves_explicit_diagnostic_details(self) -> None:
        details: dict[str, Any] = {
            "check_name": "not_null",
            "column": "customer_id",
            "expected": "non-null",
        }

        error = CheckError(
            "Validation failed",
            details=details,
        )

        assert error.details == details

    def test_preserves_empty_explicit_details(self) -> None:
        details: dict[str, Any] = {}

        error = CheckError(
            "Validation failed",
            details=details,
        )

        assert error.details is details

    def test_is_standard_python_exception(self) -> None:
        error = CheckError("Validation failed")

        assert isinstance(error, Exception)
        assert error.args == ("Validation failed",)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(CheckError, match="Validation failed"):
            raise CheckError("Validation failed")


class TestSpecializedCheckErrors:
    """Tests shared construction and behavior across specialized errors."""

    @pytest.mark.parametrize(
        "exception_type",
        [
            CheckValidationError,
            CheckExecutionError,
            CheckConfigurationError,
            CheckResultError,
            CheckRegistrationError,
            CheckTimeoutError,
        ],
        ids=[
            "validation",
            "execution",
            "configuration",
            "result",
            "registration",
            "timeout",
        ],
    )
    def test_inherits_from_check_error(
        self,
        exception_type: type[CheckError],
    ) -> None:
        assert issubclass(exception_type, CheckError)

    @pytest.mark.parametrize(
        "exception_type",
        [
            CheckValidationError,
            CheckExecutionError,
            CheckConfigurationError,
            CheckResultError,
            CheckRegistrationError,
            CheckTimeoutError,
        ],
    )
    def test_constructs_with_message(
        self,
        exception_type: type[CheckError],
    ) -> None:
        error = exception_type("Specialized failure")

        assert error.message == "Specialized failure"
        assert error.details == {}
        assert str(error) == "Specialized failure"

    @pytest.mark.parametrize(
        "exception_type",
        [
            CheckValidationError,
            CheckExecutionError,
            CheckConfigurationError,
            CheckResultError,
            CheckRegistrationError,
            CheckTimeoutError,
        ],
    )
    def test_preserves_diagnostic_details(
        self,
        exception_type: type[CheckError],
    ) -> None:
        details = {
            "component": "validation_engine",
            "failure_code": "EXECUTION_FAILED",
        }

        error = exception_type(
            "Specialized failure",
            details=details,
        )

        assert error.details == details

    @pytest.mark.parametrize(
        "exception_type",
        [
            CheckValidationError,
            CheckExecutionError,
            CheckConfigurationError,
            CheckResultError,
            CheckRegistrationError,
            CheckTimeoutError,
        ],
    )
    def test_can_be_caught_as_check_error(
        self,
        exception_type: type[CheckError],
    ) -> None:
        with pytest.raises(CheckError):
            raise exception_type("Specialized failure")


class TestCheckTimeoutError:
    """Tests timeout-specific exception inheritance."""

    def test_inherits_from_check_execution_error(self) -> None:
        assert issubclass(
            CheckTimeoutError,
            CheckExecutionError,
        )

    def test_is_recognized_as_execution_error(self) -> None:
        error = CheckTimeoutError("Execution timed out")

        assert isinstance(error, CheckExecutionError)
        assert isinstance(error, CheckError)

    def test_can_be_caught_as_execution_error(self) -> None:
        with pytest.raises(CheckExecutionError):
            raise CheckTimeoutError("Execution timed out")


class TestExceptionHierarchy:
    """Tests architectural relationships within the exception hierarchy."""

    @pytest.mark.parametrize(
        "exception_type",
        [
            CheckValidationError,
            CheckExecutionError,
            CheckConfigurationError,
            CheckResultError,
            CheckRegistrationError,
        ],
    )
    def test_specialized_errors_inherit_directly_from_check_error(
        self,
        exception_type: type[CheckError],
    ) -> None:
        assert CheckError in exception_type.__bases__

    def test_timeout_error_does_not_inherit_directly_from_check_error(
        self,
    ) -> None:
        assert CheckExecutionError in CheckTimeoutError.__bases__
        assert CheckError not in CheckTimeoutError.__bases__
