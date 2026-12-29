"""Unit and component tests for suite coordination and run artifacts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from datapulse.coordinator import runner_coordinator as coordinator_module
from datapulse.coordinator.runner_coordinator import (
    ArtifactWriteSummary,
    CoordinatedRunResult,
    SuiteRunCoordinator,
)
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, Severity
from datapulse.spec.specifications import CsvDatasetSpec, RowCountCheckSpec, SuiteSpec

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class _StubLedger:
    def latest_baseline(
        self,
        dataset_name: str,
        *,
        environment: str,
        catalog: str,
    ) -> Any:
        del dataset_name
        return None

    def record_validation_run(self, validation_run: Run, **kwargs: Any) -> None:
        del validation_run, kwargs


class _StubExecutionEngine:
    """Lightweight stand-in for CheckExecutionEngine to isolate coordinator orchestration."""

    def __init__(
        self,
        *,
        audit_ledger: Any | None = None,
        run_to_return: Run | None = None,
        execution_error: Exception | None = None,
    ) -> None:
        self.audit_ledger = audit_ledger
        self.calls: list[dict[str, Any]] = []
        self._run = run_to_return or _make_run()
        self._execution_error = execution_error

    def execute_suite(
        self,
        suite: SuiteSpec,
        dataset_spec: Any = None,
        *,
        fail_fast: bool = False,
    ) -> Run:
        self.calls.append(
            {
                "suite": suite,
                "dataset_spec": dataset_spec,
                "fail_fast": fail_fast,
            }
        )
        if self._execution_error is not None:
            raise self._execution_error
        return self._run


def _make_run(
    *,
    suite_name: str = "clinical_suite",
    dataset_name: str = "encounters",
    results: tuple[CheckResult, ...] | None = None,
) -> Run:
    start = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    finish = start + timedelta(milliseconds=25)
    check_results = results or (
        CheckResult(
            check_name="row_count_check",
            check_type="row_count",
            severity=Severity.CRITICAL,
            status=CheckStatus.PASSED,
            reason_code=None,
            message="Row count within bounds.",
            metrics={"row_count": 2},
            duration_ms=15,
        ),
    )
    return Run.from_results(
        suite_name=suite_name,
        dataset_name=dataset_name,
        environment="DEV",
        catalog="LOCAL",
        spec_sha256="a" * 64,
        started_at=start,
        finished_at=finish,
        results=check_results,
    )


def _make_suite(tmp_path: Path, *, csv_path: Path | None = None) -> SuiteSpec:
    target = csv_path or (tmp_path / "data.csv")
    if not target.exists():
        target.write_text("id,val\n1,10\n", encoding="utf-8")
    return SuiteSpec(
        name="clinical_suite",
        dataset=CsvDatasetSpec(name="encounters", path=target, header=True),
        checks=(
            RowCountCheckSpec(type="row_count", name="row_count_check", min_rows=1),
        ),
    )


class TestSuiteRunCoordinatorInit:
    def test_accepts_injected_postgres_repository(self) -> None:
        ledger = _StubLedger()
        coord = SuiteRunCoordinator(audit_ledger=ledger)
        assert coord.ledger is ledger
        assert coord.engine.audit_ledger is ledger

    def test_requires_postgres_configuration_or_injected_ledger(self) -> None:
        with pytest.raises(ValueError, match="postgres_dsn"):
            SuiteRunCoordinator()

    def test_binds_injected_ledger_when_engine_not_provided(self) -> None:
        ledger = _StubLedger()
        coord = SuiteRunCoordinator(audit_ledger=ledger)
        assert coord.engine.audit_ledger is coord.ledger

    def test_replaces_missing_injected_engine_ledger(self) -> None:
        engine = _StubExecutionEngine(audit_ledger=None)
        ledger = _StubLedger()
        coord = SuiteRunCoordinator(
            audit_ledger=ledger,
            engine=engine,  # type: ignore[arg-type]
        )

        assert coord.engine is engine
        assert engine.audit_ledger is ledger

    def test_replaces_existing_injected_engine_ledger(self) -> None:
        existing_ledger = _StubLedger()
        coordinator_ledger = _StubLedger()
        engine = _StubExecutionEngine(audit_ledger=existing_ledger)
        SuiteRunCoordinator(
            engine=engine,  # type: ignore[arg-type]
            audit_ledger=coordinator_ledger,
        )

        assert engine.audit_ledger is coordinator_ledger


class TestExecuteAndPersist:
    def test_persistence_failure_propagates_without_artifacts(
        self, tmp_path: Path
    ) -> None:
        suite = _make_suite(tmp_path)
        engine = _StubExecutionEngine(
            execution_error=RuntimeError("ledger persistence failed")
        )
        coord = SuiteRunCoordinator(
            audit_ledger=_StubLedger(),
            engine=engine,  # type: ignore[arg-type]
        )
        html_out = tmp_path / "report.html"

        with pytest.raises(RuntimeError, match="ledger persistence failed"):
            coord.execute_and_persist(suite, html_report_path=html_out)

        assert not html_out.exists()

    def test_executes_suite_without_optional_artifacts(self, tmp_path: Path) -> None:
        suite = _make_suite(tmp_path)
        expected_run = _make_run()
        engine = _StubExecutionEngine(run_to_return=expected_run)
        coord = SuiteRunCoordinator(
            audit_ledger=_StubLedger(),
            engine=engine,  # type: ignore[arg-type]
        )

        outcome = coord.execute_and_persist(suite, fail_fast=True)

        assert isinstance(outcome, CoordinatedRunResult)
        assert outcome.run is expected_run
        assert outcome.artifacts == ArtifactWriteSummary(
            html_path=None,
            json_paths=(),
            warnings=(),
        )
        assert engine.calls == [
            {"suite": suite, "dataset_spec": None, "fail_fast": True}
        ]

    def test_writes_html_and_json_artifacts_when_requested(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        suite = _make_suite(tmp_path)
        expected_run = _make_run()
        engine = _StubExecutionEngine(run_to_return=expected_run)
        coord = SuiteRunCoordinator(
            audit_ledger=_StubLedger(),
            engine=engine,  # type: ignore[arg-type]
        )

        class _StubHtmlGenerator:
            def __init__(self, suite_name: str, target_path: str) -> None:
                self.suite_name = suite_name
                self.target_path = target_path

            def generate(
                self,
                results: list[CheckResult],
                exit_code: int,
                scan_scope: object = None,
            ) -> str:
                return f"<html>{self.suite_name}:{self.target_path}:{exit_code}:{len(results)}</html>"

        monkeypatch.setattr(
            coordinator_module, "HtmlReportGenerator", _StubHtmlGenerator
        )

        html_out = tmp_path / "reports" / "health_report.html"
        json_dir = tmp_path / "json_reports"

        outcome = coord.execute_and_persist(
            suite,
            html_report_path=html_out,
            json_reports_dir=json_dir,
        )

        assert outcome.artifacts.warnings == ()
        assert outcome.artifacts.html_path == html_out
        assert html_out.exists()
        html_text = html_out.read_text(encoding="utf-8")
        assert "clinical_suite" in html_text
        assert isinstance(suite.dataset, CsvDatasetSpec)
        assert str(suite.dataset.path) in html_text

        expected_json = (
            json_dir / str(expected_run.run_id) / "row_count_check_status.json"
        )
        assert outcome.artifacts.json_paths == (expected_json,)
        assert expected_json.exists()

    def test_html_and_json_failures_become_warnings_without_altering_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        suite = _make_suite(tmp_path)
        expected_run = _make_run()
        engine = _StubExecutionEngine(run_to_return=expected_run)
        coord = SuiteRunCoordinator(
            audit_ledger=_StubLedger(),
            engine=engine,  # type: ignore[arg-type]
        )

        def _boom_html(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("disk full")

        def _boom_json(*_args: Any, **_kwargs: Any) -> Any:
            raise PermissionError("read-only dir")

        monkeypatch.setattr(coordinator_module, "HtmlReportGenerator", _boom_html)
        monkeypatch.setattr(coordinator_module, "ReportWriter", _boom_json)

        outcome = coord.execute_and_persist(
            suite,
            html_report_path=tmp_path / "out" / "report.html",
            json_reports_dir=tmp_path / "out" / "json",
        )

        assert outcome.run is expected_run
        assert outcome.run.posix_exit_code == 0
        assert outcome.artifacts.html_path is None
        assert outcome.artifacts.json_paths == ()
        assert outcome.artifacts.warnings == (
            "HTML report generation failed: disk full",
            "JSON artifact export failed: read-only dir",
        )
