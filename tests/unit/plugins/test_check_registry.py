from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for package in ("first-plugin", "second-plugin"):
        metadata = tmp_path / f"{package.replace('-', '_')}-1.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n",
            encoding="utf-8",
        )
        (metadata / "entry_points.txt").write_text(
            "[datapulse.checks]\n"
            "duplicate_plugin = datapulse.checks.builtin_checks:RowCountCheck\n",
            encoding="utf-8",
        )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ValueError) as error:
        CheckRegistry()

    message = str(error.value)
    assert "duplicate_plugin" in message
    assert "first-plugin" in message
    assert "second-plugin" in message


def test_builtin_and_plugin_type_collision_fails_registry_initialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = tmp_path / "collision_example-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: collision-example\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\n"
        "row_count = datapulse.checks.builtin_checks:UniqueCountCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ValueError) as error:
        CheckRegistry()

    message = str(error.value)
    assert "row_count" in message
    assert "RowCountCheck" in message
    assert "collision-example" in message
    assert "datapulse.checks" in message
    assert "UniqueCountCheck" in message


def test_builtin_check_cannot_be_overridden_by_direct_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_entry_points(monkeypatch, ())
    registry = CheckRegistry()

    with pytest.raises(ValueError) as error:
        registry.register("row_count", UniqueCountCheck, allow_override=True)

    assert registry.resolve("row_count") is RowCountCheck
    assert "RowCountCheck" in str(error.value)
    assert "UniqueCountCheck" in str(error.value)


def test_direct_duplicate_names_the_original_plugin_distribution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = tmp_path / "first_plugin-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: first-plugin\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\n"
        "custom_check = datapulse.checks.builtin_checks:RowCountCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = CheckRegistry()

    with pytest.raises(ValueError) as error:
        registry.register("custom_check", UniqueCountCheck)

    assert "first-plugin" in str(error.value)
    assert "UniqueCountCheck" in str(error.value)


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
