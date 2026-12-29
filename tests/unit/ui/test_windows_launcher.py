from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from fastapi import FastAPI

from datapulse.ui import windows_launcher
from datapulse.ui.fastapi_app import create_scanner_app


def test_desktop_requires_approved_configuration(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="scanner-profile.yml"):
        windows_launcher.create_desktop_app(tmp_path)


def test_main_uses_documents_for_user_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Root:
        def mainloop(self) -> None:
            pass

    received: dict[str, Path] = {}
    monkeypatch.setattr(windows_launcher.tk, "Tk", Root)
    monkeypatch.setattr(
        windows_launcher,
        "DesktopLauncher",
        lambda _root, config_directory: received.update(
            config_directory=config_directory
        ),
    )
    monkeypatch.setattr(windows_launcher.Path, "home", lambda: tmp_path)

    windows_launcher.main()

    assert received["config_directory"] == tmp_path / "Documents" / "DataPulse"


@pytest.mark.parametrize(
    ("configured_column", "expected_column"),
    [(None, "era_document_id"), ("request_id", "request_id")],
)
def test_desktop_uses_per_user_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_column: str | None,
    expected_column: str,
) -> None:
    profile = tmp_path / "scanner-profile.yml"
    policy = tmp_path / "ledger_target.yml"
    profile.touch()
    policy.touch()
    monkeypatch.setattr(
        windows_launcher, "resolve_postgres_dsn", lambda _dsn, *, env_file: "test-dsn"
    )
    expected = FastAPI()
    received: dict[str, object] = {}

    def create_app(**kwargs: object) -> FastAPI:
        received.update(kwargs)
        return expected

    monkeypatch.setattr(windows_launcher, "create_databricks_scanner_app", create_app)
    monkeypatch.delenv("DATAPULSE_REQUEST_ID_COLUMN", raising=False)
    if configured_column is not None:
        monkeypatch.setenv("DATAPULSE_REQUEST_ID_COLUMN", configured_column)

    assert windows_launcher.create_desktop_app(tmp_path) is expected
    assert received == {
        "profile_path": profile,
        "ledger_policy_path": policy,
        "postgres_dsn": "test-dsn",
        "request_id_column": expected_column,
    }


def test_desktop_starts_loopback_service_and_shuts_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_provider(_environment: str, _mkv_number: str | None) -> list[str]:
        raise RuntimeError("controlled provider failure")

    app = create_scanner_app(
        coordinator_factory=lambda *_args: None,
        suite_builder=lambda *_args: None,
        source_systems_provider=fail_provider,
    )

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ready": True}

    class Widget:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def pack(self, **kwargs: object) -> None:
            pass

        def config(self, **kwargs: object) -> None:
            pass

        def set(self, value: str) -> None:
            pass

    class Root:
        def title(self, value: str) -> None:
            pass

        def resizable(self, width: bool, height: bool) -> None:
            pass

        def protocol(self, name: str, callback: object) -> None:
            pass

        def after(self, delay: int, callback: object) -> None:
            pass

        def destroy(self) -> None:
            pass

    monkeypatch.setattr(windows_launcher, "create_desktop_app", lambda _path: app)
    monkeypatch.setattr(windows_launcher.tk, "Label", Widget)
    monkeypatch.setattr(windows_launcher.tk, "Button", Widget)
    monkeypatch.setattr(windows_launcher.tk, "StringVar", Widget)
    opened: list[str] = []
    monkeypatch.setattr(
        windows_launcher.webbrowser, "open", lambda url: opened.append(url) or True
    )
    launcher = windows_launcher.DesktopLauncher(Root(), tmp_path)  # type: ignore[arg-type]
    try:
        deadline = time.monotonic() + 10
        while not launcher.opened and time.monotonic() < deadline:
            launcher._poll()
            time.sleep(0.05)
        assert launcher.opened
        assert launcher.url is not None
        assert opened == [launcher.url]
        with urlopen(f"{launcher.url}/health", timeout=5) as response:
            assert response.read() == b'{"ready":true}'
        with pytest.raises(HTTPError) as error:
            urlopen(
                f"{launcher.url}/api/source-systems?environment=DEV",
                timeout=5,
            )
        assert error.value.code == 502
        assert b"Unable to query distinct source systems" in error.value.read()
    finally:
        launcher.stop()
        launcher.worker.join(timeout=10)
    assert not launcher.worker.is_alive()
    diagnostic_log = tmp_path / "scanner-diagnostics.log"
    assert "[DP-SOURCE-SYSTEM-DIAG]" in diagnostic_log.read_text(encoding="utf-8")
    assert "controlled provider failure" in diagnostic_log.read_text(encoding="utf-8")


def test_databricks_execution_does_not_import_duckdb() -> None:
    code = """
import importlib.abc
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

class NoDuckDB(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "duckdb" or fullname.startswith("duckdb."):
            raise ModuleNotFoundError("DuckDB is not installed")
        return None

class RowCursor:
    description = [("row_count",)]

    def fetchone(self):
        return (1,)

    def fetchall(self):
        return [(1,)]

sys.meta_path.insert(0, NoDuckDB())
from datapulse.coordinator import check_execution_engine as module
from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, Severity
from datapulse.spec.specifications import DatabricksDatasetSpec, RowCountCheckSpec, SuiteSpec
from datapulse.ui.windows_launcher import create_desktop_app

target = DatabricksDatasetSpec(
    name="target",
    catalog="main",
    schema="quality",
    table_name="results",
)
suite = SuiteSpec(
    name="test",
    dataset=target,
    checks=(
        RowCountCheckSpec(
            name="count",
            type="row_count",
            min_rows=1,
        ),
    ),
)
ledger = MagicMock()
engine = module.CheckExecutionEngine(
    audit_ledger=ledger, databricks_engine_factory=lambda: object(),
    profile_name="profile", profile_sha256="a" * 64,
)
module.pin_delta_snapshot = lambda spec, connection: spec.model_copy(update={"version": 1})
module.get_databricks_session_user = lambda connection: "user"
row_engine = SimpleNamespace(execute=lambda query: RowCursor())
engine._open_initialized_connection = lambda *args: (
    row_engine,
    SimpleNamespace(
        dialect="databricks",
        con=row_engine,
        engine=row_engine,
        virtual_table_identifier="main.quality.results",
        format_relation=lambda relation=None: (
            relation or "main.quality.results"
        ),
        get_table_columns=lambda: {"count": "BIGINT"},
    ),
)
engine._resolve_baseline = lambda *args, **kwargs: (None, False)
engine._evaluate_spec = lambda spec, context, active_baseline=None: CheckResult(
    check_name="count", check_type="row_count", severity=Severity.CRITICAL,
    status=CheckStatus.PASSED, reason_code=None, message="Passed", metrics={}, duration_ms=0,
)
run = engine.execute_suite(suite)
assert run.overall_status == CheckStatus.PASSED
ledger.record_validation_run.assert_called_once()
assert "duckdb" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
