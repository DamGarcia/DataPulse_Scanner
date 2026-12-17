from __future__ import annotations

import importlib
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import pytest
import typer
from rich.console import Console

from datapulse.coordinator.runner_coordinator import (
    ArtifactWriteSummary,
    CoordinatedRunResult,
)
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ReasonCode, Severity

cli_main = importlib.import_module("datapulse.cli.main")
_DSN = "postgresql://scanner@ledger.example.com:5432/datapulse"


class _Ledger:
    def __init__(
        self,
        events: list[str],
        identity: tuple[str | None, str, int | None],
    ) -> None:
        self.events = events
        self.identity = identity

    def ledger_identity_state(self) -> tuple[str | None, str, int | None]:
        self.events.append("identity")
        return self.identity

    def migrate_schema(self) -> None:
        self.events.append("migrate")

    def set_ledger_identity(self, ledger_id: str) -> None:
        self.events.append(f"set:{ledger_id}")


def _write_policy(path: Path) -> None:
    path.write_text(
        "ledger_id: shared-prod\n"
        "host: ledger.example.com\n"
        "port: 5432\n"
        "database: datapulse\n",
        encoding="utf-8",
    )


def _run_migration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    identity: tuple[str | None, str, int | None],
) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "PostgresAuditLedgerRepository",
        lambda _dsn: _Ledger(events, identity),
    )
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    cli_main.migrate_ledger(
        postgres_dsn=_DSN,
        env_file=tmp_path / ".env",
        ledger_policy=policy_path,
    )
    return events


def test_migration_rejects_conflicting_identity_before_schema_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "PostgresAuditLedgerRepository",
        lambda _dsn: _Ledger(events, ("other-ledger", "datapulse", 5432)),
    )
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    with pytest.raises(typer.Exit):
        cli_main.migrate_ledger(
            postgres_dsn=_DSN,
            env_file=tmp_path / ".env",
            ledger_policy=policy_path,
        )

    assert events == ["identity"]


def test_migration_preflights_before_migrating_then_claims_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = _run_migration(monkeypatch, tmp_path, (None, "datapulse", 5432))

    assert events == ["identity", "migrate", "set:shared-prod"]


def test_migration_is_idempotent_for_the_approved_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = _run_migration(
        monkeypatch,
        tmp_path,
        ("shared-prod", "datapulse", 5432),
    )

    assert events == ["identity", "migrate", "set:shared-prod"]


def test_render_run_groups_within_table_scans_under_main_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 17, 14, 0, tzinfo=UTC)
    approved = CheckResult(
        check_name="check_cluster_detection__approved",
        check_type="cluster_detection",
        severity=Severity.WARNING,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.DATASET_NOT_FOUND,
        message="Approved relation was not found.",
        metrics={
            "scan_relation_role": "approved",
            "scan_relation": "approved_dataset",
        },
        duration_ms=3,
    )
    target = CheckResult(
        check_name="check_cluster_detection",
        check_type="cluster_detection",
        severity=Severity.WARNING,
        status=CheckStatus.PASSED,
        reason_code=None,
        message="No clusters found.",
        metrics={
            "scan_relation_role": "unapproved_target",
            "scan_relation": "view_target_dataset",
        },
        duration_ms=85,
    )
    run = Run.from_results(
        suite_name="sample_suite",
        dataset_name="stability_results",
        environment="DEV",
        catalog="LOCAL",
        spec_sha256="a" * 64,
        started_at=now,
        finished_at=now,
        results=(approved, target),
    )
    outcome = CoordinatedRunResult(
        run=run,
        artifacts=ArtifactWriteSummary(),
    )
    output = StringIO()
    monkeypatch.setattr(
        cli_main,
        "console",
        Console(file=output, force_terminal=False, width=180),
    )

    cli_main._render_run(outcome, planned_checks=1)

    rendered = output.getvalue()
    assert rendered.count("check_cluster_detection") == 1
    assert "check_cluster_detection__approved" not in rendered
    assert "baseline relation" in rendered
    assert "target relation" in rendered
    assert "approved_dataset" not in rendered
    assert "view_target_dataset" not in rendered
