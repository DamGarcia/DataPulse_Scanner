from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from datapulse.ui.fastapi_app import create_scanner_app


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


def test_run_rejects_source_system_not_returned_by_environment_lookup() -> None:
    engine = _Engine([("CRM",)])
    app = create_scanner_app(
        env_catalog_map={"DEV": "sdcp_dcmc_dev"},
        postgres_dsn="postgresql://db",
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
