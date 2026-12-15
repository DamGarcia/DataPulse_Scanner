from __future__ import annotations

import csv
import ipaddress
from pathlib import Path
from typing import Any

import typer
import uvicorn

from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ui.fastapi_app import create_scanner_app

app = typer.Typer(
    name="datapulse-ui",
    help="Run the DataPulse Scanner local HTML application.",
    add_completion=False,
)


class _CsvSourceCursor:
    def __init__(self, rows: list[tuple[str]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[str]]:
        return self._rows


class _CsvSourceEngine:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def execute(self, _query: str) -> _CsvSourceCursor:
        values: set[str] = set()
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                value = str(row.get("source_system_name") or "").strip()
                if value:
                    values.add(value)
        return _CsvSourceCursor([(value,) for value in sorted(values)])

    def close(self) -> None:
        return None


@app.callback(invoke_without_command=True)
def serve(
    postgres_dsn: str | None = typer.Option(
        None,
        "--postgres-dsn",
        envvar="DATAPULSE_POSTGRES_DSN",
        help="PostgreSQL DSN for the shared audit ledger.",
    ),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Loopback host for the local scanner UI.",
    ),
    port: int = typer.Option(
        8765,
        "--port",
        min=1,
        max=65535,
        help="Loopback port for the local scanner UI.",
    ),
    target_csv: Path = typer.Option(
        Path("stability_data.csv"),
        "--target-csv",
        exists=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    baseline_csv: Path = typer.Option(
        Path("stability_result.csv"),
        "--baseline-csv",
        exists=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
) -> None:
    if not postgres_dsn or not postgres_dsn.strip():
        raise typer.BadParameter(
            "PostgreSQL DSN is required via --postgres-dsn or "
            "DATAPULSE_POSTGRES_DSN.",
        )
    try:
        parsed_host = ipaddress.ip_address(host)
    except ValueError as exc:
        raise typer.BadParameter("Host must be an IPv4 or IPv6 loopback address.") from exc
    if not parsed_host.is_loopback:
        raise typer.BadParameter("Host must be an IPv4 or IPv6 loopback address.")

    from datapulse.coordinator.execution_engine import ExecutionEngine
    from datapulse.coordinator.runner_coordinator import SuiteRunCoordinator
    from datapulse.spec.specifications import (
        CrossTableComparisonCheckSpec,
        CsvDatasetSpec,
        RowCountCheckSpec,
        SuiteSpec,
    )

    def suite_builder(validated: Any) -> SuiteSpec:
        return SuiteSpec(
            name="local_scanner_suite",
            dataset=CsvDatasetSpec(
                name="stability_results",
                path=target_csv,
                header=True,
            ),
            checks=(
                RowCountCheckSpec(
                    type="row_count",
                    name="row_count",
                    min_rows=1,
                ),
                CrossTableComparisonCheckSpec(
                    type="cross_table_comparison",
                    name="cross_table_comparison",
                    baseline_table="stability_result",
                    dedup_key_fields=("mkv_number",),
                    metadata_fields=("source_system_name",),
                    compare_columns=("value_numeric",),
                    target_environment=validated.environment,
                ),
            ),
        )

    def coordinator_factory(
        environment: str,
        audit_ledger: AuditLedgerRepository,
    ) -> SuiteRunCoordinator:
        return SuiteRunCoordinator(
            engine=ExecutionEngine(
                audit_ledger=audit_ledger,
                environment=environment,
                catalog="LOCAL",
                baseline_csv_spec=CsvDatasetSpec(
                    name="stability_result",
                    path=baseline_csv,
                    header=True,
                ),
            ),
            audit_ledger=audit_ledger,
        )

    fastapi_app = create_scanner_app(
        env_catalog_map={
            "DEV": "LOCAL",
            "TEST": "LOCAL",
            "UAT": "LOCAL",
            "PROD": "LOCAL",
        },
        coordinator_factory=coordinator_factory,
        suite_builder=suite_builder,
        postgres_dsn=postgres_dsn,
        sql_engine_factory=lambda _environment: _CsvSourceEngine(target_csv),
    )
    uvicorn.run(fastapi_app, host=str(parsed_host), port=port)


if __name__ == "__main__":
    app()
