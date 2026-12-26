from __future__ import annotations

import importlib
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from datapulse.coordinator.runner_coordinator import (
    ArtifactWriteSummary,
    CoordinatedRunResult,
)
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.spec.specifications import PluginCheckSpec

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
        self.dsn = _DSN

    def ledger_identity_state(self) -> tuple[str | None, str, int | None]:
        self.events.append("identity")
        return self.identity

    def ledger_identity(self) -> tuple[str | None, str, int | None]:
        self.events.append("identity")
        return self.identity

    def migrate_schema(self) -> None:
        self.events.append("migrate")

    def set_ledger_identity(self, ledger_id: str) -> None:
        self.events.append(f"set:{ledger_id}")

    def activate_scanner_profile(
        self, _name: str, _digest: str, _revision: str
    ) -> None:
        self.events.append("activate")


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


@pytest.mark.parametrize(
    "identity",
    [
        ("other-ledger", "datapulse", 5432),
        ("shared-prod", "other", 5432),
        ("shared-prod", "datapulse", None),
        ("shared-prod", "datapulse", 5433),
    ],
)
def test_migration_rejects_conflicting_identity_before_schema_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    identity: tuple[str | None, str, int | None],
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "PostgresAuditLedgerRepository",
        lambda _dsn: _Ledger(events, identity),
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


def test_migration_rejects_wrong_dsn_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    ledger = _Ledger(events, (None, "datapulse", 5432))
    ledger.dsn = "postgresql://scanner@other.example.com:5432/datapulse"
    monkeypatch.setattr(cli_main, "PostgresAuditLedgerRepository", lambda _dsn: ledger)
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    with pytest.raises(typer.Exit):
        cli_main.migrate_ledger(
            postgres_dsn=ledger.dsn,
            env_file=tmp_path / ".env",
            ledger_policy=policy_path,
        )

    assert events == []


@pytest.mark.parametrize("ledger_id", [None, "unassigned"])
def test_migration_preflights_before_migrating_then_claims_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ledger_id: str | None,
) -> None:
    events = _run_migration(monkeypatch, tmp_path, (ledger_id, "datapulse", 5432))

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


@pytest.mark.parametrize(
    "command",
    ["run", "activate-profile"],
)
@pytest.mark.parametrize("ledger_id", ["other-ledger", "unassigned"])
def test_unapproved_target_blocks_cli_operations(
    command: str,
    ledger_id: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "PostgresAuditLedgerRepository",
        lambda _dsn: _Ledger(events, (ledger_id, "datapulse", 5432)),
    )
    monkeypatch.setattr(cli_main, "load_suite", lambda _path: object())
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)
    input_path = tmp_path / "input.yml"
    input_path.write_text("placeholder", encoding="utf-8")
    args = (
        ["run", str(input_path)]
        if command == "run"
        else ["ledger", "activate-profile", str(input_path), "--revision", "test"]
    )
    result = CliRunner().invoke(
        cli_main.app,
        [*args, "--postgres-dsn", _DSN, "--ledger-policy", str(policy_path)],
    )

    assert result.exit_code != 0
    assert "identity does not match" in " ".join(result.output.split())
    assert events == ["identity"]


def test_profile_activation_uses_approved_ledger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "PostgresAuditLedgerRepository",
        lambda _dsn: _Ledger(events, ("shared-prod", "datapulse", 5432)),
    )
    monkeypatch.setattr(
        cli_main,
        "load_scanner_profile",
        lambda _path: (SimpleNamespace(profile_name="scanner"), "a" * 64),
    )
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)
    profile_path = tmp_path / "profile.yml"
    profile_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(
        cli_main.app,
        [
            "ledger",
            "activate-profile",
            str(profile_path),
            "--revision",
            "test",
            "--postgres-dsn",
            _DSN,
            "--ledger-policy",
            str(policy_path),
        ],
    )

    assert result.exit_code == 0
    assert events == ["identity", "activate"]


def test_dry_run_does_not_require_ledger_approval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        cli_main,
        "load_suite",
        lambda _path: SimpleNamespace(
            name="test", checks=(), dataset=SimpleNamespace(name="data")
        ),
    )
    input_path = tmp_path / "input.yml"
    input_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(cli_main.app, ["run", str(input_path), "--dry-run"])

    assert result.exit_code == 0


def test_dry_run_reports_check_type_collisions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = tmp_path / "conflicting_check-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: conflicting-check\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\n"
        "row_count = datapulse.checks.builtin_checks:RowCountCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    suite = tmp_path / "suite.yml"
    suite.write_text(
        "name: example\n"
        "dataset:\n"
        "  kind: csv\n"
        "  name: data\n"
        "  path: missing.csv\n"
        "  header: 0\n"
        "checks:\n"
        "  - name: count\n"
        "    type: row_count\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli_main.app, ["run", str(suite), "--dry-run"])

    assert result.exit_code == 2
    assert "row_count" in result.output
    assert "conflicting-check" in result.output
    assert "RowCountCheck" in result.output


def test_dry_run_reports_plugin_lifecycle_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "overriding_plugin_cli.py").write_text(
        "from datapulse.core.check_contract import BaseCheck\n"
        "class OverridingCheck(BaseCheck):\n"
        "    def pre_check(self, context): pass\n"
        "    def run_check(self, context): pass\n"
        "    def evaluate(self, context): pass\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "overriding_plugin_cli-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: overriding-plugin-cli\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        "[datapulse.checks]\noverriding = overriding_plugin_cli:OverridingCheck\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    suite = tmp_path / "suite.yml"
    suite.write_text(
        "name: example\n"
        "dataset:\n"
        "  kind: csv\n"
        "  name: data\n"
        "  path: missing.csv\n"
        "  header: 0\n"
        "checks:\n"
        "  - name: plugin\n"
        "    type: overriding\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli_main.app, ["run", str(suite), "--dry-run"])

    assert result.exit_code == 2
    assert "overriding" in result.output
    assert "PLUGIN_LOAD_FAILED" in result.output
    assert "evaluate" in result.output


def test_dry_run_reports_all_check_type_resolution_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def broken_load() -> type:
        raise ImportError("optional dependency unavailable")

    entry_points = (SimpleNamespace(name="broken_plugin", load=broken_load),)
    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda *, group: entry_points),
    )
    suite = SimpleNamespace(
        name="test",
        checks=(
            PluginCheckSpec(name="missing_check", type="missing_plugin"),
            PluginCheckSpec(name="broken_check", type="broken_plugin"),
        ),
        dataset=SimpleNamespace(name="data"),
    )
    monkeypatch.setattr(cli_main, "load_suite", lambda _path: suite)
    coordinator_calls: list[object] = []
    monkeypatch.setattr(
        cli_main,
        "SuiteRunCoordinator",
        lambda *args, **kwargs: coordinator_calls.append((args, kwargs)),
    )
    input_path = tmp_path / "input.yml"
    input_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(cli_main.app, ["run", str(input_path), "--dry-run"])

    assert result.exit_code == 2
    assert "input.yml" in result.output
    assert "missing_check" in result.output
    assert "checks['missing_check'].type" in result.output
    assert "missing_plugin" in result.output
    assert "UNKNOWN_CHECK_TYPE" in result.output
    assert "broken_check" in result.output
    assert "checks['broken_check'].type" in result.output
    assert "broken_plugin" in result.output
    assert "PLUGIN_LOAD_FAILED" in result.output
    assert "optional dependency unavailable" in result.output
    assert coordinator_calls == []


def test_dry_run_resolves_plugin_without_constructing_or_evaluating_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class PluginEvaluator(BaseCheck):
        @classmethod
        def from_spec(cls, spec: Any, **kwargs: Any) -> PluginEvaluator:
            del kwargs
            events.append("construct")
            return cls(name=spec.name, severity=spec.severity)

        def pre_check(self, context: Any) -> None:
            del context
            events.append("evaluate")

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            del context
            return CheckStatus.PASSED, None, "ok", {}

    def load_plugin() -> type[PluginEvaluator]:
        events.append("load")
        return PluginEvaluator

    entry_points = (SimpleNamespace(name="valid_plugin", load=load_plugin),)
    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda *, group: entry_points),
    )
    suite = SimpleNamespace(
        name="test",
        checks=(PluginCheckSpec(name="custom_check", type="valid_plugin"),),
        dataset=SimpleNamespace(name="data"),
    )
    monkeypatch.setattr(cli_main, "load_suite", lambda _path: suite)
    input_path = tmp_path / "input.yml"
    input_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(cli_main.app, ["run", str(input_path), "--dry-run"])

    assert result.exit_code == 0
    assert events == ["load"]


def test_run_reports_missing_results_without_claiming_fail_fast_on_setup_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recorded: list[Run] = []

    class Ledger:
        def record_validation_run(
            self, run: Run, *, new_baseline: object = None
        ) -> None:
            assert new_baseline is None
            recorded.append(run)

    ledger = Ledger()
    monkeypatch.setattr(cli_main, "PostgresAuditLedgerRepository", lambda _dsn: ledger)
    monkeypatch.setattr(cli_main, "approve_ledger_target", lambda repo, _path: repo)
    monkeypatch.setattr(
        "datapulse.core.registry.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda *, group: ()),
    )
    output = StringIO()
    monkeypatch.setattr(
        cli_main,
        "console",
        Console(file=output, force_terminal=False, width=180),
    )
    input_path = tmp_path / "suite.yml"
    input_path.write_text(
        "name: example\n"
        "dataset:\n"
        "  kind: csv\n"
        "  name: data\n"
        "  path: missing.csv\n"
        "  header: true\n"
        "checks:\n"
        "  - name: unknown\n"
        "    type: missing_plugin\n"
        "  - name: count\n"
        "    type: row_count\n"
        "    min_rows: 1\n",
        encoding="utf-8",
    )
    policy_path = tmp_path / "ledger.yml"
    policy_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(
        cli_main.app,
        [
            "run",
            str(input_path),
            "--postgres-dsn",
            _DSN,
            "--ledger-policy",
            str(policy_path),
        ],
    )

    assert result.exit_code == 2
    assert len(recorded) == 1, result.output
    rendered = output.getvalue()
    assert "UNKNOWN_CHECK_TYPE" in rendered
    assert "1 of 2 checks have no result" in rendered
    assert "fail-fast stopped the run" not in rendered


def test_run_counts_grouped_scan_results_as_one_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 14, 0, tzinfo=UTC)
    results = tuple(
        CheckResult(
            check_name=name,
            check_type="cluster_detection",
            severity=Severity.WARNING,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
            message="Invalid configuration.",
            metrics={"scan_relation_role": role},
            duration_ms=0,
        )
        for name, role in (
            ("cluster__approved", "approved"),
            ("cluster", "unapproved_target"),
        )
    )
    run = Run.from_results(
        suite_name="example",
        dataset_name="data",
        environment="DEV",
        catalog="LOCAL",
        spec_sha256="a" * 64,
        started_at=now,
        finished_at=now,
        results=results,
    )
    outcome = CoordinatedRunResult(run=run, artifacts=ArtifactWriteSummary())
    monkeypatch.setattr(
        cli_main,
        "load_suite",
        lambda _path: SimpleNamespace(
            checks=(object(), object()), dataset=SimpleNamespace()
        ),
    )
    monkeypatch.setattr(cli_main, "PostgresAuditLedgerRepository", lambda _dsn: object())
    monkeypatch.setattr(cli_main, "approve_ledger_target", lambda repo, _path: repo)
    monkeypatch.setattr(
        cli_main,
        "SuiteRunCoordinator",
        lambda **_kwargs: SimpleNamespace(execute_and_persist=lambda *a, **kw: outcome),
    )
    output = StringIO()
    monkeypatch.setattr(
        cli_main,
        "console",
        Console(file=output, force_terminal=False, width=180),
    )
    input_path = tmp_path / "suite.yml"
    input_path.write_text("placeholder", encoding="utf-8")
    policy_path = tmp_path / "ledger.yml"
    policy_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(
        cli_main.app,
        [
            "run",
            str(input_path),
            "--postgres-dsn",
            _DSN,
            "--ledger-policy",
            str(policy_path),
        ],
    )

    assert result.exit_code == 2
    assert "1 of 2 checks have no result" in output.getvalue()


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


def test_run_preserves_gate_status_when_cli_output_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 14, 0, tzinfo=UTC)
    passing_check = CheckResult(
        check_name="quality_gate",
        check_type="row_count",
        severity=Severity.CRITICAL,
        status=CheckStatus.PASSED,
        reason_code=None,
        message="Row count is within the configured range.",
        duration_ms=1,
    )
    run = Run.from_results(
        suite_name="example",
        dataset_name="data",
        environment="DEV",
        catalog="LOCAL",
        spec_sha256="a" * 64,
        started_at=now,
        finished_at=now,
        results=(passing_check,),
    )
    outcome = CoordinatedRunResult(
        run=run,
        artifacts=ArtifactWriteSummary(warnings=("HTML report generation failed.",)),
    )
    suite = SimpleNamespace(
        checks=(object(),),
        dataset=SimpleNamespace(name="data"),
    )
    monkeypatch.setattr(cli_main, "load_suite", lambda _path: suite)
    monkeypatch.setattr(cli_main, "resolve_postgres_dsn", lambda dsn, **_kwargs: dsn)
    monkeypatch.setattr(
        cli_main, "PostgresAuditLedgerRepository", lambda _dsn: object()
    )
    monkeypatch.setattr(
        cli_main, "approve_ledger_target", lambda ledger, _path: ledger
    )
    monkeypatch.setattr(cli_main, "ExecutionEngine", lambda **_kwargs: object())
    monkeypatch.setattr(
        cli_main,
        "SuiteRunCoordinator",
        lambda **_kwargs: SimpleNamespace(
            execute_and_persist=lambda *_args, **_kwargs: outcome
        ),
    )

    def fail_output(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("output stream is unavailable")

    monkeypatch.setattr(cli_main.console, "print", fail_output)
    monkeypatch.setattr(cli_main.err_console, "print", fail_output)
    suite_path = tmp_path / "suite.yml"
    suite_path.write_text("placeholder", encoding="utf-8")

    result = CliRunner().invoke(
        cli_main.app,
        [
            "run",
            str(suite_path),
            "--postgres-dsn",
            _DSN,
            "--ledger-policy",
            str(tmp_path / "ledger.yml"),
        ],
    )

    assert run.exit_code is ExitCode.OK
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("command", "expected_exit_code"),
    [
        ("version", 0),
        ("valid-dry-run", 0),
        ("invalid-dry-run", 2),
    ],
)
def test_non_gate_cli_outcomes_keep_exit_codes_when_output_fails(
    command: str,
    expected_exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_output(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("output stream is unavailable")

    monkeypatch.setattr(cli_main.console, "print", fail_output)
    monkeypatch.setattr(cli_main.err_console, "print", fail_output)
    if command == "version":
        args = ["version"]
    else:
        suite_path = tmp_path / "suite.yml"
        suite_path.write_text(
            "malformed: [\n"
            if command == "invalid-dry-run"
            else (
                "name: example\n"
                "dataset:\n"
                "  kind: csv\n"
                "  name: data\n"
                "  path: missing.csv\n"
                "  header: true\n"
                "checks:\n"
                "  - name: row_count\n"
                "    type: row_count\n"
            ),
            encoding="utf-8",
        )
        args = ["run", str(suite_path), "--dry-run"]

    result = CliRunner().invoke(cli_main.app, args)

    assert result.exit_code == expected_exit_code


def test_ledger_configuration_error_keeps_run_error_exit_code_when_output_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_main, "resolve_postgres_dsn", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cli_main.err_console,
        "print",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("output stream is unavailable")
        ),
    )

    result = CliRunner().invoke(cli_main.app, ["ledger", "migrate"])

    assert result.exit_code == 2
