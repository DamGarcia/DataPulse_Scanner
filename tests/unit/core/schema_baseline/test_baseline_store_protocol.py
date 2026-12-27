"""Unit tests for baseline storage exceptions and protocol definitions.

Verifies:
    - BaselineConflictError inheritance from RuntimeError.
    - Preservation of exception messages.
    - BaselineStore inheritance from typing.Protocol.
    - Declaration and callability of required protocol methods.
    - Public method signatures for baseline retrieval and append operations.
    - Structural contract consistency of the BaselineStore interface.
"""

from inspect import getmro, signature
from typing import Protocol

from datapulse.core.baseline_store import BaselineConflictError, BaselineStore

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class TestBaselineConflictError:
    def test_is_runtime_error_subclass(self) -> None:
        assert issubclass(BaselineConflictError, RuntimeError)

    def test_preserves_error_message(self) -> None:
        message = "duplicate baseline"

        error = BaselineConflictError(message)

        assert str(error) == message


class TestBaselineStoreProtocol:
    def test_inherits_from_protocol(self) -> None:
        assert Protocol in getmro(BaselineStore)

    def test_declares_get_latest(self) -> None:
        assert "get_latest" in BaselineStore.__dict__
        assert callable(BaselineStore.get_latest)

    def test_declares_append(self) -> None:
        assert "append" in BaselineStore.__dict__
        assert callable(BaselineStore.append)

    def test_get_latest_signature(self) -> None:
        parameters = tuple(signature(BaselineStore.get_latest).parameters)

        assert parameters == ("self", "dataset_name")

    def test_append_signature(self) -> None:
        parameters = tuple(signature(BaselineStore.append).parameters)

        assert parameters == ("self", "baseline")
