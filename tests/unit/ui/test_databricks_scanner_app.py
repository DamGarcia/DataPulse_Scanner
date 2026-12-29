from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from datapulse.checks.builtin_checks import UniqueCountCheck
from datapulse.context.sources.databricks_source import build_databricks_relation_query
from datapulse.coordinator.scan_validation import validate_scan_parameters
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.ui import ui_launcher
from datapulse.ui.scanner_profile import ScannerProfile, load_scanner_profile
from datapulse.ui.ui_launcher import (
    _build_databricks_suite,
    create_databricks_scanner_app,
)
from tests.unit.unit_test_utils import build_runtime_context

_PROFILE = """\
profile_name: stability
server_hostname: workspace.example.com
http_path: /sql/1.0/warehouses/example
environments:
  DEV:
    target:
      dataset_name: stability_results
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_results
    comparison:
      dataset_name: stability_result
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_result
"""


class _Ledger:
    def latest_baseline(
        self,
        _dataset_name: str,
        *,
        environment: str,
        catalog: str,
    ) -> None:
        del environment, catalog
        return None

    def record_validation_run(self, _validation_run: Any, **_kwargs: Any) -> None:
        raise AssertionError("stale profiles must not execute a scan")


class _ProfileReader:
    def __init__(self, active_hash: str | None) -> None:
        self.active_hash = active_hash

    def active_profile_sha256(self, _profile_name: str) -> str | None:
        return self.active_hash


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


class _Engine:
    def __init__(self) -> None:
        self.closed = False

    def execute(self, _query: str) -> _Cursor:
        return _Cursor([("ERP",), ("CRM",)])

    def close(self) -> None:
        self.closed = True


def test_databricks_ui_startup_reports_check_type_collisions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")

    with pytest.raises(ValueError) as error:
        create_databricks_scanner_app(
            profile_path=path,
            postgres_dsn=None,
            profile_revision_reader=_ProfileReader(None),
        )

    assert "row_count" in str(error.value)
    assert "conflicting-check" in str(error.value)
    assert "RowCountCheck" in str(error.value)


def test_databricks_suite_uses_profile_relations_and_scoped_filters(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    profile, _ = load_scanner_profile(path)
    validated = validate_scan_parameters(
        environment="DEV",
        mkv_number="MKV-1042",
        request_ids="1001,1002",
        source_system_filter="CRM",
        automated_run=False,
    )

    suite = _build_databricks_suite(validated, profile, "request_id")

    assert suite.dataset.kind == "databricks"
    assert suite.dataset.version is None
    assert suite.dataset.catalog == "analytics_dev"
    assert [filter_.column for filter_ in suite.dataset.filters] == [
        "mkv_number",
        "request_id",
        "source_system_name",
    ]
    mkv_filter = suite.dataset.filters[0]
    assert (mkv_filter.operator, mkv_filter.value) == ("RLIKE", "^mkv?[- ]*1042$")
    assert suite.checks[1].baseline_table == "stability_result"


def test_databricks_suite_scans_all_non_null_request_ids(tmp_path: Path) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    profile, _ = load_scanner_profile(path)
    validated = validate_scan_parameters(
        environment="DEV", mkv_number="MKV-1042", request_ids=""
    )

    suite = _build_databricks_suite(validated, profile, "request_id")

    assert [(flt.column, flt.operator, flt.value) for flt in suite.dataset.filters] == [
        ("mkv_number", "RLIKE", "^mkv?[- ]*1042$"),
        ("request_id", "!=", None),
    ]
    assert "`request_id` IS NOT NULL" in build_databricks_relation_query(suite.dataset)


def test_databricks_suite_enables_all_builtin_checks_with_sample_settings(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    profile, _ = load_scanner_profile(path)
    validated = validate_scan_parameters(
        environment="DEV",
        mkv_number="MKV-1042",
        request_ids="1001",
        source_system_filter=None,
        automated_run=False,
    )

    suite = _build_databricks_suite(validated, profile, "request_id")
    checks = {check.type: check for check in suite.checks}
    assert set(checks) == {
        "row_count",
        "cross_table_comparison",
        "not_null",
        "unique",
        "schema_regression",
        "drift",
        "cluster_detection",
        "levenshtein_match",
        "data_pattern_anomaly",
        "domain_rule_scan",
    }
    assert len(suite.checks) == len(checks)
    assert not CheckRegistry().validate_specs(suite.checks)

    sample_path = Path(__file__).resolve().parents[3] / "config.yaml"
    sample = yaml.safe_load(sample_path.read_text(encoding="utf-8"))
    for settings in sample["checks"]:
        check_type = settings["type"]
        if check_type in {"row_count", "cross_table_comparison", "unique"}:
            continue
        actual = checks[check_type].model_dump(mode="json")
        for field, value in settings.items():
            if field not in {"name", "uom_comparison_table"}:
                assert actual[field] == value, (check_type, field)

    assert checks["domain_rule_scan"].uom_comparison_table == "stability_result"
    pattern = checks["data_pattern_anomaly"]
    assert pattern.check_whitespace is True
    assert pattern.columns is None


def test_databricks_suite_uniqueness_uses_full_composite_key(
    tmp_path: Path, con: Any
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    profile, _ = load_scanner_profile(path)
    validated = validate_scan_parameters(
        environment="DEV",
        mkv_number="MKV-1042",
        request_ids="1001",
        source_system_filter=None,
        automated_run=False,
    )
    suite = _build_databricks_suite(validated, profile, "request_id")
    spec = next(check for check in suite.checks if check.type == "unique")
    check = UniqueCountCheck.from_spec(spec)
    con.execute(
        "CREATE TABLE target_view (mkv_number VARCHAR, batch_number VARCHAR, "
        "batch_utilization VARCHAR, test_name VARCHAR, test_component VARCHAR, "
        "stability_condition VARCHAR, time_point VARCHAR, supply_chain_stage VARCHAR)"
    )
    original = (
        "MKV-1042",
        "batch",
        "use",
        "test",
        "component",
        "condition",
        "time",
        "stage",
    )
    con.execute("INSERT INTO target_view VALUES (?, ?, ?, ?, ?, ?, ?, ?)", original)
    for index in range(len(original)):
        variant = list(original)
        variant[index] += "_different"
        con.execute("INSERT INTO target_view VALUES (?, ?, ?, ?, ?, ?, ?, ?)", variant)
    context = build_runtime_context(con, "target_view", dialect="duckdb")

    assert check.evaluate(context).status is CheckStatus.PASSED

    con.execute("INSERT INTO target_view VALUES (?, ?, ?, ?, ?, ?, ?, ?)", original)
    result = check.evaluate(context)
    assert result.status is CheckStatus.FAILED
    assert result.reason_code is ReasonCode.DUPLICATES_FOUND
    assert result.metrics["duplicate_count"] == 1


@pytest.mark.parametrize(
    ("options", "expected_column"),
    [({}, "era_document_id"), ({"request_id_column": "request_id"}, "request_id")],
)
def test_databricks_app_uses_default_and_explicit_request_id_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, str],
    expected_column: str,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        ui_launcher,
        "create_scanner_app",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    create_databricks_scanner_app(
        profile_path=path,
        postgres_dsn=None,
        profile_revision_reader=_ProfileReader(None),
        **options,
    )
    validated = validate_scan_parameters(
        environment="DEV",
        mkv_number="MKV-1042",
        request_ids="1001",
        source_system_filter=None,
        automated_run=False,
    )

    suite = captured["suite_builder"](validated)

    assert suite.dataset.filters[1].column == expected_column
    assert expected_column in suite.checks[1].dedup_key_fields


def test_databricks_source_lookup_uses_profile_adapter(tmp_path: Path) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    _, local_hash = load_scanner_profile(path)
    engine = _Engine()
    app = create_databricks_scanner_app(
        profile_path=path,
        postgres_dsn=None,
        audit_ledger_repository=_Ledger(),
        profile_revision_reader=_ProfileReader(local_hash),
        databricks_engine_factory=lambda: engine,
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/source-systems",
            params={"environment": "DEV", "mkv_number": "MKV-1042"},
        )

    assert response.status_code == 200
    assert response.json()["source_systems"] == ["CRM", "ERP"]
    assert engine.closed


def test_databricks_scan_blocks_when_profile_is_stale(tmp_path: Path) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    _, local_hash = load_scanner_profile(path)
    app = create_databricks_scanner_app(
        profile_path=path,
        postgres_dsn=None,
        audit_ledger_repository=_Ledger(),
        profile_revision_reader=_ProfileReader("0" * 64),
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

    assert local_hash != "0" * 64
    assert response.status_code == 409
    assert "profile 'stability' is stale" in response.json()["detail"]


def test_databricks_scan_blocks_when_profile_revision_is_unregistered(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    app = create_databricks_scanner_app(
        profile_path=path,
        postgres_dsn=None,
        audit_ledger_repository=_Ledger(),
        profile_revision_reader=_ProfileReader(None),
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

    assert response.status_code == 409
    assert "No active PostgreSQL profile revision" in response.json()["detail"]


def test_databricks_scan_requires_restart_after_local_profile_changes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text(_PROFILE, encoding="utf-8")
    _, initial_hash = load_scanner_profile(path)
    app = create_databricks_scanner_app(
        profile_path=path,
        postgres_dsn=None,
        audit_ledger_repository=_Ledger(),
        profile_revision_reader=_ProfileReader(initial_hash),
    )
    path.write_text(_PROFILE + "\n# updated\n", encoding="utf-8")

    with TestClient(app) as client:
        response = client.post(
            "/api/scans",
            json={
                "environment": "DEV",
                "mkv_number": "MKV-1042",
                "request_ids": "1001",
            },
        )

    assert response.status_code == 409
    assert "changed after startup" in response.json()["detail"]


def test_profile_requires_registered_environments() -> None:
    with pytest.raises(ValidationError, match="at least one environment"):
        ScannerProfile(
            profile_name="stability",
            server_hostname="workspace.example.com",
            http_path="/sql/1.0/warehouses/example",
            environments={},
        )
