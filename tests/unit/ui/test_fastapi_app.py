from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from datapulse.presentation.html_report_generator import HtmlReportGenerator
from datapulse.ui.fastapi_app import create_scanner_app
from datapulse.ui.ui_launcher import create_local_scanner_app

_UI_FIXTURE_DIR = Path(__file__).parents[2] / "fixtures" / "ui"
_REPO_ROOT = Path(__file__).parents[3]


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


class _Engine:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.closed = False

    def execute(self, _query: str) -> _Cursor:
        return _Cursor(self.rows)

    def close(self) -> None:
        self.closed = True


class _MemoryLedger:
    def __init__(self) -> None:
        self.runs: list[Any] = []

    def latest_baseline(
        self,
        _dataset_name: str,
        *,
        environment: str,
        catalog: str,
    ) -> None:
        del environment, catalog
        return None

    def record_validation_run(self, validation_run: Any, **_kwargs: Any) -> None:
        self.runs.append(validation_run)


def test_run_rejects_source_system_not_returned_by_environment_lookup() -> None:
    engine = _Engine([("CRM",)])
    app = create_scanner_app(
        env_catalog_map={"DEV": "sdcp_dcmc_dev"},
        audit_ledger_repository=_MemoryLedger(),
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        sql_engine_factory=lambda _env: engine,
    )

    client = TestClient(app)
    response = client.post(
        "/api/scans",
        json={
            "environment": "DEV",
            "mkv_number": "MK1042",
            "request_ids": "101,102",
            "source_system_filter": "UNKNOWN",
        },
    )

    assert response.status_code == 400
    assert "distinct value" in response.json()["detail"]


def test_local_ui_lists_source_systems_for_selected_mkv() -> None:
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
        postgres_dsn=None,
        audit_ledger_repository=_MemoryLedger(),
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/source-systems",
            params={"environment": "DEV", "mkv_number": "MKV-1042"},
        )

    assert response.status_code == 200
    assert response.json()["source_systems"] == ["CRM", "ERP"]


def test_source_systems_are_canonicalized_at_the_fastapi_seam() -> None:
    engine = _Engine(
        [
            (" ERP ",),
            ("crm",),
            ("CRM",),
            ("",),
            (None,),
            ("  ",),
        ]
    )
    app = create_scanner_app(
        env_catalog_map={"DEV": "sdcp_dcmc_dev"},
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        sql_engine_factory=lambda _env: engine,
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/source-systems",
            params={"environment": "DEV", "mkv_number": "MKV-1042"},
        )

    assert response.status_code == 200
    assert response.json()["source_systems"] == ["crm", "ERP"]


def test_scan_requires_audit_ledger_configuration() -> None:
    app = create_scanner_app(
        env_catalog_map={"DEV": "LOCAL"},
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1001",
            },
        )

    assert response.status_code == 503
    assert "PostgreSQL audit ledger DSN is not configured" in response.json()["detail"]


def test_local_ui_scopes_scans_and_persists_both_pass_and_fail_results() -> None:
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
        postgres_dsn=None,
        audit_ledger_repository=ledger,
    )
    with TestClient(app) as client:
        landing = client.get("/")
        passed = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1001",
                "source_system_filter": "CRM",
            },
        )
        mismatch = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1002",
                "source_system_filter": "CRM",
            },
        )
        excluded_source = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1003",
                "source_system_filter": "CRM",
            },
        )
        excluded_mkv = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-2042",
                "request_ids": "1001",
                "source_system_filter": "CRM",
            },
        )

    assert landing.status_code == 200
    assert "DataPulse Scanner" in landing.text
    assert passed.status_code == 200
    assert passed.json()["overall_status"] == "PASSED"
    assert passed.json()["exit_code"] == 0
    assert "Data Quality Health Indicators" in passed.json()["report_html"]
    assert "Check results" in passed.json()["report_html"]
    assert "Download HTML report" in landing.text
    assert mismatch.status_code == 200
    assert mismatch.json()["overall_status"] == "FAILED"
    assert excluded_source.status_code == 400
    assert "empty dataset" in excluded_source.json()["detail"]
    assert excluded_mkv.status_code == 400
    assert "empty dataset" in excluded_mkv.json()["detail"]
    assert len(ledger.runs) == 2


def test_scan_rejects_manual_report_path() -> None:
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
        postgres_dsn=None,
        audit_ledger_repository=_MemoryLedger(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1001",
                "html_report_path": "report.html",
            },
        )
    assert response.status_code == 422


def test_report_failure_reports_that_scan_was_saved(monkeypatch: MonkeyPatch) -> None:
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
        postgres_dsn=None,
        audit_ledger_repository=ledger,
    )

    def fail_report(*_args: Any, **_kwargs: Any) -> str:
        raise ValueError("report failed")

    monkeypatch.setattr(HtmlReportGenerator, "generate", fail_report)
    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1001",
            },
        )
    assert response.status_code == 500
    assert "scan was saved" in response.json()["detail"]
    assert len(ledger.runs) == 1


def test_local_ui_smoke_scans_supplied_csv_pair() -> None:
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=_REPO_ROOT / "stability_data.csv",
        baseline_csv=_REPO_ROOT / "stability_result.csv",
        postgres_dsn=None,
        request_id_column="test_id",
        audit_ledger_repository=ledger,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-810001",
                "request_ids": "110001",
                "source_system_filter": "LIMS",
            },
        )

    assert response.status_code == 200
    assert response.json()["overall_status"] == "PASSED"
    assert response.json()["dataset_name"] == "stability_results"
    assert len(ledger.runs) == 1
