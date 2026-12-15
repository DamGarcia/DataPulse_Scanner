"""Application coordinator wiring suite execution, GxP ledger persistence, and reports."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from datapulse.coordinator.execution_engine import ExecutionEngine
from datapulse.core.check_result import Run
from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository
from datapulse.presentation.execution_results_writer import ReportWriter
from datapulse.presentation.html_report_generator import HtmlReportGenerator
from datapulse.spec.specifications import SuiteSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArtifactWriteSummary:
    """Paths and non-fatal errors produced while writing optional report artifacts."""

    html_path: Path | None = None
    json_paths: tuple[Path, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CoordinatedRunResult:
    """Outcome of a suite run persisted to the audit ledger with optional artifacts."""

    run: Run
    artifacts: ArtifactWriteSummary


class SuiteRunCoordinator:
    """Coordinates ExecutionEngine, an audit-ledger repository, and report writers."""

    def __init__(
        self,
        engine: ExecutionEngine | None = None,
        audit_ledger: AuditLedgerRepository | None = None,
        *,
        postgres_dsn: str | None = None,
        postgres_schema_name: str = "datapulse_audit",
    ) -> None:
        if audit_ledger is None:
            if not postgres_dsn:
                raise ValueError(
                    "SuiteRunCoordinator requires postgres_dsn or an injected audit_ledger."
                )
            audit_ledger = PostgresAuditLedgerRepository(
                postgres_dsn,
                schema_name=postgres_schema_name,
            )
        self.ledger = audit_ledger
        if engine is None:
            self.engine = ExecutionEngine(audit_ledger=self.ledger)
        else:
            self.engine = engine
            if self.engine.audit_ledger is None:
                logger.warning(
                    "Injected ExecutionEngine has audit_ledger=None; "
                    "SuiteRunCoordinator will not mutate engine.audit_ledger."
                )

    def execute_and_persist(
        self,
        suite: SuiteSpec,
        *,
        fail_fast: bool = False,
        html_report_path: Path | None = None,
        json_reports_dir: Path | None = None,
    ) -> CoordinatedRunResult:
        """Execute the suite, persist all GxP ledger records, and write requested reports."""
        run = self.engine.execute_suite(suite, fail_fast=fail_fast)
        artifacts = self._write_artifacts(
            suite=suite,
            run=run,
            html_report_path=html_report_path,
            json_reports_dir=json_reports_dir,
        )
        return CoordinatedRunResult(
            run=run,
            artifacts=artifacts,
        )

    @staticmethod
    def _write_html_report(
        *,
        suite: SuiteSpec,
        run: Run,
        html_report_path: Path,
    ) -> Path:
        target_label = str(getattr(suite.dataset, "path", None) or run.dataset_name)
        generator = HtmlReportGenerator(
            suite_name=run.suite_name,
            target_path=target_label,
        )
        html_content = generator.generate(
            results=list(run.results),
            exit_code=run.posix_exit_code,
        )
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        html_report_path.write_text(html_content, encoding="utf-8")
        return html_report_path

    @staticmethod
    def _write_json_reports(
        *,
        run: Run,
        json_reports_dir: Path,
    ) -> tuple[Path, ...]:
        writer = ReportWriter(json_reports_dir)
        run_id_str = str(run.run_id)
        written = [
            writer.write_check_status(result, suite_run_id=run_id_str)
            for result in run.results
        ]
        return tuple(written)

    @classmethod
    def _write_artifacts(
        cls,
        *,
        suite: SuiteSpec,
        run: Run,
        html_report_path: Path | None,
        json_reports_dir: Path | None,
    ) -> ArtifactWriteSummary:
        """Generate HTML and/or per-check JSON files without mutating the run verdict."""
        written_html: Path | None = None
        written_json: tuple[Path, ...] = ()
        warnings: list[str] = []

        if html_report_path is not None:
            try:
                written_html = cls._write_html_report(
                    suite=suite,
                    run=run,
                    html_report_path=html_report_path,
                )
            except Exception as exc:  # noqa: BLE001 - report I/O must not mask exit code
                warnings.append(f"HTML report generation failed: {exc}")

        if json_reports_dir is not None:
            try:
                written_json = cls._write_json_reports(
                    run=run,
                    json_reports_dir=json_reports_dir,
                )
            except Exception as exc:  # noqa: BLE001 - report I/O must not mask exit code
                warnings.append(f"JSON artifact export failed: {exc}")

        return ArtifactWriteSummary(
            html_path=written_html,
            json_paths=written_json,
            warnings=tuple(warnings),
        )
