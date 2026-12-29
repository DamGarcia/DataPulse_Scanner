from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from typer.testing import CliRunner

from datapulse.presentation.html_report_generator import HtmlReportGenerator
from datapulse.ui import ui_launcher
from datapulse.ui.fastapi_app import create_scanner_app
from datapulse.ui.ui_launcher import app as launcher_app
from datapulse.ui.ui_launcher import create_local_scanner_app

_UI_FIXTURE_DIR = Path(__file__).parents[2] / "fixtures" / "ui"
_REPO_ROOT = Path(__file__).parents[3]


def test_local_ui_startup_reports_check_type_collisions(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    metadata = tmp_path / "conflicting_check-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: conflicting-check\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\nrow_count = datapulse.checks.builtin_checks:RowCountCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ValueError) as error:
        create_local_scanner_app(
            target_csv=_UI_FIXTURE_DIR / "target.csv",
            baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
            postgres_dsn=None,
        )

    assert "row_count" in str(error.value)
    assert "conflicting-check" in str(error.value)
    assert "RowCountCheck" in str(error.value)


def test_ui_launcher_reports_check_type_collisions(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    metadata = tmp_path / "conflicting_check-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: conflicting-check\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\nrow_count = datapulse.checks.builtin_checks:RowCountCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    result = CliRunner().invoke(
        launcher_app,
        [
            "--postgres-dsn",
            "postgresql://localhost/datapulse",
            "--ledger-policy",
            str(tmp_path / "policy.yml"),
            "--target-csv",
            str(_UI_FIXTURE_DIR / "target.csv"),
            "--baseline-csv",
            str(_UI_FIXTURE_DIR / "baseline.csv"),
        ],
    )

    assert result.exit_code == 2
    assert "row_count" in result.output
    assert "conflicting-check" in result.output
    assert "RowCountCheck" in result.output


@pytest.mark.parametrize("failure_stage", ["app", "server"])
def test_ui_server_startup_failure_uses_run_error_exit_code(
    failure_stage: str,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    if failure_stage == "app":
        monkeypatch.setattr(
            ui_launcher,
            "create_local_scanner_app",
            lambda **_kwargs: (_ for _ in ()).throw(
                RuntimeError("scanner setup unavailable")
            ),
        )
    else:
        monkeypatch.setattr(
            ui_launcher,
            "create_local_scanner_app",
            lambda **_kwargs: object(),
        )
        monkeypatch.setattr(
            ui_launcher.uvicorn,
            "run",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                OSError("server socket unavailable")
            ),
        )

    result = CliRunner().invoke(
        launcher_app,
        [
            "--postgres-dsn",
            "postgresql://localhost/datapulse",
            "--ledger-policy",
            str(tmp_path / "ledger.yml"),
            "--target-csv",
            str(_UI_FIXTURE_DIR / "target.csv"),
            "--baseline-csv",
            str(_UI_FIXTURE_DIR / "baseline.csv"),
        ],
    )

    assert result.exit_code == 2


@pytest.mark.parametrize("databricks", [False, True])
@pytest.mark.parametrize(
    ("option", "expected_column"),
    [([], "era_document_id"), (["--request-id-column", "request_id"], "request_id")],
)
def test_ui_launcher_passes_default_and_explicit_request_id_column(
    databricks: bool,
    option: list[str],
    expected_column: str,
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    received: dict[str, Any] = {}
    factory = (
        "create_databricks_scanner_app" if databricks else "create_local_scanner_app"
    )
    monkeypatch.setattr(
        ui_launcher, factory, lambda **kwargs: received.update(kwargs) or object()
    )
    monkeypatch.setattr(ui_launcher.uvicorn, "run", lambda *_args, **_kwargs: None)
    args = [
        "--postgres-dsn",
        "postgresql://localhost/datapulse",
        "--ledger-policy",
        str(tmp_path / "policy.yml"),
        "--target-csv",
        str(_UI_FIXTURE_DIR / "target.csv"),
        "--baseline-csv",
        str(_UI_FIXTURE_DIR / "baseline.csv"),
        *option,
    ]
    if databricks:
        args.extend(["--profile", str(tmp_path / "profile.yml")])

    result = CliRunner().invoke(launcher_app, args)

    assert result.exit_code == 0, result.output
    assert received["request_id_column"] == expected_column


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
    app = create_scanner_app(
        audit_ledger_repository=_MemoryLedger(),
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        source_systems_provider=lambda _env, _mkv: ["CRM"],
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
    app = create_scanner_app(
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        source_systems_provider=lambda _env, _mkv: [
            " ERP ",
            "crm",
            "CRM",
            "",
            None,
            "  ",
        ],
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/source-systems",
            params={"environment": "DEV", "mkv_number": "MKV-1042"},
        )

    assert response.status_code == 200
    assert response.json()["source_systems"] == ["crm", "ERP"]


def test_source_system_provider_failure_is_logged_without_exposing_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail_provider(_env: str, _mkv: str | None) -> list[str]:
        raise RuntimeError("controlled provider failure")

    app = create_scanner_app(
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        source_systems_provider=fail_provider,
    )

    with caplog.at_level(logging.ERROR, logger="datapulse.ui.fastapi_app"):
        with TestClient(app) as client:
            response = client.get(
                "/api/source-systems",
                params={"environment": "DEV"},
            )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Unable to query distinct source systems for the selected environment."
    )
    assert "controlled provider failure" in caplog.text


def test_scan_requires_audit_ledger_configuration() -> None:
    app = create_scanner_app(
        coordinator_factory=lambda _env, _ledger: (_ for _ in ()).throw(
            AssertionError("coordinator must not run")
        ),
        suite_builder=lambda _validated: (_ for _ in ()).throw(
            AssertionError("suite must not build")
        ),
        source_systems_provider=lambda _env, _mkv: ["CRM"],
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
        request_id_column="request_id",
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
    assert excluded_source.status_code == 200
    assert excluded_source.json()["exit_code"] == 1
    assert excluded_mkv.status_code == 200
    assert excluded_mkv.json()["exit_code"] == 1
    assert len(ledger.runs) == 4


def test_local_ui_scans_with_default_request_id_column(tmp_path: Path) -> None:
    paths = []
    for name in ("target.csv", "baseline.csv"):
        path = tmp_path / name
        contents = (_UI_FIXTURE_DIR / name).read_text(encoding="utf-8")
        path.write_text(
            contents.replace("request_id,", "era_document_id,", 1), encoding="utf-8"
        )
        paths.append(path)
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=paths[0],
        baseline_csv=paths[1],
        postgres_dsn=None,
        audit_ledger_repository=ledger,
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

    assert response.status_code == 200
    assert response.json()["overall_status"] == "PASSED"
    assert len(ledger.runs) == 1


@pytest.mark.parametrize(("request_ids", "expected_count"), [("", 2), ("1", 1)])
def test_local_ui_scans_requested_scope_and_records_it(
    tmp_path: Path, request_ids: str, expected_count: int
) -> None:
    target = tmp_path / "target.csv"
    baseline = tmp_path / "baseline.csv"
    rows = (
        "request_id,mkv_number,source_system_name,value_numeric\n"
        "1,MKV-1042,CRM,10\n"
        "2,MKV-1042,CRM,20\n"
        ",MKV-1042,CRM,30\n"
        "3,MKV-2042,CRM,40\n"
    )
    target.write_text(rows, encoding="utf-8")
    baseline.write_text(rows, encoding="utf-8")
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=target,
        baseline_csv=baseline,
        postgres_dsn=None,
        request_id_column="request_id",
        audit_ledger_repository=ledger,
    )

    with TestClient(app) as client:
        payload = {"environment": "DEV", "mkv_number": "MKV-1042"}
        if request_ids:
            payload["request_ids"] = request_ids
        response = client.post("/api/scans", json=payload)

    assert response.status_code == 200, response.text
    run = ledger.runs[0]
    assert run.results[0].metrics["row_count"] == expected_count
    assert run.scan_scope.mkv_number == "mkv-1042"
    assert run.scan_scope.request_ids == ((1,) if request_ids else ())
    assert ("All non-null request IDs" in response.json()["report_html"]) is (
        not request_ids
    )


def test_empty_target_skips_comparison_and_records_failed_row_count() -> None:
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=_UI_FIXTURE_DIR / "baseline.csv",
        postgres_dsn=None,
        request_id_column="request_id",
        audit_ledger_repository=ledger,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={"environment": "DEV", "mkv_number": "MKV-9999"},
        )
    assert response.status_code == 200, response.text
    run = ledger.runs[0]
    assert run.posix_exit_code == 1
    assert run.results[0].status == "FAILED"
    assert run.results[1].status == "SKIPPED"


def test_empty_target_still_requires_approved_request_id_column(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.csv"
    baseline.write_text("mkv_number,value_numeric\nMKV-1042,10\n", encoding="utf-8")
    ledger = _MemoryLedger()
    app = create_local_scanner_app(
        target_csv=_UI_FIXTURE_DIR / "target.csv",
        baseline_csv=baseline,
        postgres_dsn=None,
        request_id_column="request_id",
        audit_ledger_repository=ledger,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/scans", json={"environment": "DEV", "mkv_number": "MKV-9999"}
        )
    assert response.status_code == 200, response.text
    assert ledger.runs[0].results[1].status == "ERROR"
    assert "request_id" in ledger.runs[0].results[1].message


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
        request_id_column="request_id",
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
