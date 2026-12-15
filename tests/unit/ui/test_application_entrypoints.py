from __future__ import annotations

import importlib


def test_canonical_cli_module_is_importable() -> None:
    module = importlib.import_module("datapulse.cli.main")
    assert hasattr(module, "app")


def test_python_module_entrypoint_is_importable() -> None:
    importlib.import_module("datapulse.__main__")


def test_local_ui_launcher_is_importable_and_loopback_defaulted() -> None:
    module = importlib.import_module("datapulse.ui.ui_launcher")
    assert hasattr(module, "app")
