"""Unit tests for BaseRegistry in registry.py."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from datapulse.core.registry import BaseRegistry  # adjust import path as needed

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name,
# ruff: noqa: D101, D102, D103, D107, D105


class TestInitialization:
    """Verify initial state and optional entry-point discovery."""

    def test_initializes_empty_without_plugin_discovery(self) -> None:
        with patch(
            "datapulse.core.registry.importlib.metadata.entry_points"
        ) as mock_eps:
            reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")

        assert reg._registry == {}
        mock_eps.assert_not_called()

    def test_initializes_with_entry_point_group_triggers_discovery(self) -> None:
        ep = SimpleNamespace(name="custom_check", load=lambda: object)
        mock_select = MagicMock(return_value=[ep])
        mock_eps = MagicMock(return_value=SimpleNamespace(select=mock_select))

        with patch("datapulse.core.registry.importlib.metadata.entry_points", mock_eps):
            reg: BaseRegistry[str, object] = BaseRegistry(
                namespace="checks",
                entry_point_group="datapulse.checks",
            )

        mock_select.assert_called_once_with(group="datapulse.checks")
        assert reg.resolve("custom_check") is object


class TestRegistrationAndResolution:
    """Verify registration storage, exact-key lookup, and missing-key errors."""

    def test_register_and_resolve_exact_key(self) -> None:
        reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")
        handler = type("DummyCheck", (), {})

        reg.register("null_count", handler)

        assert reg.resolve("null_count") is handler

    def test_resolve_missing_key_raises_key_error_with_namespace(self) -> None:
        reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")

        with pytest.raises(KeyError, match=r"\[checks\].*missing_key"):
            reg.resolve("missing_key")

    def test_resolve_is_exact_match_not_case_or_prefix_insensitive(self) -> None:
        reg: BaseRegistry[str, int] = BaseRegistry(namespace="ns")
        reg.register("alpha.beta", 1)

        with pytest.raises(KeyError):
            reg.resolve("ALPHA.BETA")
        with pytest.raises(KeyError):
            reg.resolve("alpha")


class TestCollisionAndOverrideBehavior:
    """Verify collision detection, idempotent re-registration, and explicit overrides."""

    def test_register_different_handler_without_override_raises_value_error(
        self,
    ) -> None:
        reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")
        first = type("FirstCheck", (), {})
        second = type("SecondCheck", (), {})
        reg.register("dup_key", first)

        with pytest.raises(ValueError, match=r"\[checks\] Collision for 'dup_key'"):
            reg.register("dup_key", second)

        assert reg.resolve("dup_key") is first

    def test_register_same_handler_without_override_is_idempotent(self) -> None:
        reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")
        handler = type("SameCheck", (), {})
        reg.register("same_key", handler)

        reg.register("same_key", handler)

        assert reg.resolve("same_key") is handler

    def test_register_with_allow_override_replaces_existing_handler(self) -> None:
        reg: BaseRegistry[str, type] = BaseRegistry(namespace="checks")
        placeholder = type("PlaceholderLoader", (), {})
        concrete = type("ConcreteLoader", (), {})
        reg.register("csv", placeholder)

        reg.register("csv", concrete, allow_override=True)

        assert reg.resolve("csv") is concrete


class TestPluginDiscoveryAndFailureHandling:
    """Verify entry-point loading, partial failure resilience, and discovery errors."""

    def test_discovers_and_registers_multiple_plugins(self) -> None:
        handler_a = type("PluginA", (), {})
        handler_b = type("PluginB", (), {})
        eps = [
            SimpleNamespace(name="plugin_a", load=lambda: handler_a),
            SimpleNamespace(name="plugin_b", load=lambda: handler_b),
        ]
        mock_eps = MagicMock(
            return_value=SimpleNamespace(select=MagicMock(return_value=eps))
        )

        with patch("datapulse.core.registry.importlib.metadata.entry_points", mock_eps):
            reg: BaseRegistry[str, type] = BaseRegistry(
                namespace="checks",
                entry_point_group="datapulse.checks",
            )

        assert reg.resolve("plugin_a") is handler_a
        assert reg.resolve("plugin_b") is handler_b

    def test_failing_plugin_does_not_block_remaining_plugins(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        good_handler = type("HealthyPlugin", (), {})

        def broken_load() -> object:
            raise RuntimeError("import boom")

        eps = [
            SimpleNamespace(name="broken_plugin", load=broken_load),
            SimpleNamespace(name="healthy_plugin", load=lambda: good_handler),
        ]
        mock_eps = MagicMock(
            return_value=SimpleNamespace(select=MagicMock(return_value=eps))
        )

        with (
            patch("datapulse.core.registry.importlib.metadata.entry_points", mock_eps),
            caplog.at_level(logging.ERROR, logger="datapulse.core.registry"),
        ):
            reg: BaseRegistry[str, object] = BaseRegistry(
                namespace="checks",
                entry_point_group="datapulse.checks",
            )

        assert reg.resolve("healthy_plugin") is good_handler
        with pytest.raises(KeyError):
            reg.resolve("broken_plugin")
        assert any("broken_plugin" in rec.message for rec in caplog.records)
        failure = reg._plugin_failures_for("broken_plugin")
        assert len(failure) == 1
        assert failure[0].exception_type == "RuntimeError"
        assert failure[0].message == "import boom"

    def test_duplicate_plugin_entry_points_are_retained_as_failure(self) -> None:
        first_handler = type("FirstPlugin", (), {})
        second_handler = type("SecondPlugin", (), {})
        eps = [
            SimpleNamespace(name="duplicate_plugin", load=lambda: first_handler),
            SimpleNamespace(name="duplicate_plugin", load=lambda: second_handler),
        ]
        mock_eps = MagicMock(
            return_value=SimpleNamespace(select=MagicMock(return_value=eps))
        )

        with patch("datapulse.core.registry.importlib.metadata.entry_points", mock_eps):
            reg: BaseRegistry[str, type] = BaseRegistry(
                namespace="checks",
                entry_point_group="datapulse.checks",
            )

        assert reg.resolve("duplicate_plugin") is first_handler
        failure = reg._plugin_failures_for("duplicate_plugin")
        assert len(failure) == 1
        assert failure[0].exception_type == "DuplicateEntryPointError"
        assert "Multiple plugin entry points" in failure[0].message

    def test_plugin_collision_during_discovery_is_caught_and_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        existing_handler = type("Existing", (), {})
        conflicting_handler = type("Conflicting", (), {})
        eps = [SimpleNamespace(name="dup_check", load=lambda: conflicting_handler)]
        mock_eps = MagicMock(
            return_value=SimpleNamespace(select=MagicMock(return_value=eps))
        )

        reg: BaseRegistry[str, object] = BaseRegistry(namespace="checks")
        reg.register("dup_check", existing_handler)

        with (
            patch("datapulse.core.registry.importlib.metadata.entry_points", mock_eps),
            caplog.at_level(logging.ERROR, logger="datapulse.core.registry"),
        ):
            reg._discover_plugins("datapulse.checks")

        assert reg.resolve("dup_check") is existing_handler
        assert any(
            "dup_check" in record.getMessage() and record.levelno == logging.ERROR
            for record in caplog.records
        )

    def test_entry_points_failure_is_handled_gracefully_and_logs_debug(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch(
                "datapulse.core.registry.importlib.metadata.entry_points",
                side_effect=OSError("metadata unreadable"),
            ),
            caplog.at_level(logging.DEBUG, logger="datapulse.core.registry"),
        ):
            reg: BaseRegistry[str, object] = BaseRegistry(
                namespace="checks",
                entry_point_group="datapulse.checks",
            )

        assert reg._registry == {}
        assert any("datapulse.checks" in rec.message for rec in caplog.records)
        failure = reg._plugin_discovery_failure_for("datapulse.checks")
        assert failure is not None
        assert failure.exception_type == "OSError"
        assert failure.message == "metadata unreadable"


class TestLightweightGenericInstantiation:
    """Minimal runtime check that non-string keys work as intended by Generic[K, V]."""

    def test_type_keys_work_at_runtime(self) -> None:
        SpecKey = type("FakeSpec", (), {})
        LoaderVal = type("FakeLoader", (), {})
        reg: BaseRegistry[type, type] = BaseRegistry(namespace="loaders")

        reg.register(SpecKey, LoaderVal)

        assert reg.resolve(SpecKey) is LoaderVal
