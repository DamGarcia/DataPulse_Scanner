from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from datapulse.checks.builtin_checks import RowCountCheck, UniqueCountCheck
from datapulse.core.common import ReasonCode
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.specifications import PluginCheckSpec, RowCountCheckSpec


def _install_entry_points(
    monkeypatch: pytest.MonkeyPatch, entries: tuple[object, ...]
) -> None:
    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda *, group: entries),
    )


def test_unregistered_plugin_type_is_reported_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_entry_points(monkeypatch, ())
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="custom_check", type="missing_plugin"),)
    )

    assert len(issues) == 1
    assert issues[0].check_name == "custom_check"
    assert issues[0].check_type == "missing_plugin"
    assert issues[0].reason_code is ReasonCode.UNKNOWN_CHECK_TYPE


def test_referenced_plugin_load_failure_includes_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_load() -> type:
        raise ImportError("dependency unavailable")

    entry_point = SimpleNamespace(name="broken_plugin", load=broken_load)
    _install_entry_points(monkeypatch, (entry_point,))
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="broken_check", type="broken_plugin"),)
    )

    assert len(issues) == 1
    assert issues[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "ImportError: dependency unavailable" in issues[0].message


def test_resolvable_custom_plugin_type_has_no_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_point = SimpleNamespace(name="custom_plugin", load=lambda: RowCountCheck)
    _install_entry_points(monkeypatch, (entry_point,))
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="custom_check", type="custom_plugin"),)
    )

    assert issues == ()
    assert registry.resolve("custom_plugin") is RowCountCheck


def test_registered_non_check_class_is_plugin_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_point = SimpleNamespace(name="invalid_plugin", load=lambda: object)
    _install_entry_points(monkeypatch, (entry_point,))
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="invalid_check", type="invalid_plugin"),)
    )

    assert len(issues) == 1
    assert issues[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "must be a BaseCheck subclass" in issues[0].message


def test_unrelated_plugin_failure_does_not_block_builtin_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_load() -> type:
        raise ImportError("dependency unavailable")

    entry_point = SimpleNamespace(name="unrelated_plugin", load=broken_load)
    _install_entry_points(monkeypatch, (entry_point,))
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (RowCountCheckSpec(name="row_count_check", type="row_count"),)
    )

    assert issues == ()


def test_duplicate_custom_entry_points_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_points = (
        SimpleNamespace(name="duplicate_plugin", load=lambda: object),
        SimpleNamespace(name="duplicate_plugin", load=lambda: str),
    )
    _install_entry_points(monkeypatch, entry_points)
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="duplicate_check", type="duplicate_plugin"),)
    )

    assert len(issues) == 1
    assert issues[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "Multiple plugin entry points" in issues[0].message


def test_builtin_registration_takes_precedence_over_plugin_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_point = SimpleNamespace(name="row_count", load=lambda: UniqueCountCheck)
    _install_entry_points(monkeypatch, (entry_point,))
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (RowCountCheckSpec(name="row_count_check", type="row_count"),)
    )

    assert issues == ()
    assert registry.resolve("row_count") is RowCountCheck


def test_entry_point_discovery_failure_is_reported_for_custom_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed_discovery() -> object:
        raise OSError("metadata unavailable")

    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points", failed_discovery
    )
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="custom_check", type="custom_plugin"),)
    )

    assert len(issues) == 1
    assert issues[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "OSError: metadata unavailable" in issues[0].message


def test_discovery_failure_does_not_invalidate_resolved_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def entries() -> Iterator[object]:
        yield SimpleNamespace(name="resolved_plugin", load=lambda: RowCountCheck)
        raise OSError("later entry point unreadable")

    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda *, group: entries()),
    )
    registry = CheckRegistry()

    issues = registry.validate_specs(
        (PluginCheckSpec(name="resolved_check", type="resolved_plugin"),)
    )

    assert issues == ()
