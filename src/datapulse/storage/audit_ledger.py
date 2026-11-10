"""Persistent audit trail repository using DuckDB for historical quality gate tracking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb

from datapulse.core.models.results import Run

logger = logging.getLogger(__name__)


class QualityGateAuditLedgerRepository:
    """Manages append-only persistence of validation runs and individual check findings."""

    def __init__(
        self, database_path: Path | str = "datapulse_audit_ledger.duckdb"
    ) -> None:
        self.database_path: str = str(database_path)
        self._initialize_ledger_tables()

    def _get_connection(self) -> Any:
        """Establish a connection to the persistent DuckDB storage file."""

        return duckdb.connect(database=self.database_path)

    def _initialize_ledger_tables(self) -> None:
        """Create append-only relational audit tables if they do not already exist."""
        ddl_runs_table: str = """
        CREATE TABLE IF NOT EXISTS validation_runs (
            run_id VARCHAR PRIMARY KEY,
            suite_name VARCHAR NOT NULL,
            dataset_name VARCHAR NOT NULL,
            spec_sha256 VARCHAR NOT NULL,
            started_at TIMESTAMP NOT NULL,
            finished_at TIMESTAMP NOT NULL,
            overall_status VARCHAR NOT NULL,
            exit_code VARCHAR NOT NULL,
            total_checks INTEGER NOT NULL
        );
        """
        ddl_check_results_table: str = """
        CREATE TABLE IF NOT EXISTS check_findings (
            finding_id VARCHAR PRIMARY KEY,
            run_id VARCHAR NOT NULL,
            check_name VARCHAR NOT NULL,
            check_type VARCHAR NOT NULL,
            severity VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            reason_code VARCHAR,
            message VARCHAR NOT NULL,
            metrics_json VARCHAR,
            duration_ms INTEGER NOT NULL,
            FOREIGN KEY (run_id) REFERENCES validation_runs(run_id)
        );
        """
        con = self._get_connection()
        try:
            con.execute(ddl_runs_table)
            con.execute(ddl_check_results_table)
        finally:
            con.close()

    def record_validation_run(self, validation_run: Run) -> None:
        """Persist a completed validation run and all constituent check results."""
        con = self._get_connection()
        try:
            con.execute(
                """
                INSERT INTO validation_runs (
                    run_id, suite_name, dataset_name, spec_sha256,
                    started_at, finished_at, overall_status, exit_code, total_checks
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    str(validation_run.run_id),
                    validation_run.suite_name,
                    validation_run.dataset_name,
                    validation_run.spec_sha256,
                    validation_run.started_at,
                    validation_run.finished_at,
                    validation_run.overall_status.value,
                    validation_run.exit_code.value,
                    len(validation_run.results),
                ],
            )

            for index, finding in enumerate(validation_run.results):
                finding_id: str = f"{validation_run.run_id}_{index}"
                con.execute(
                    """
                    INSERT INTO check_findings (
                        finding_id, run_id, check_name, check_type, severity,
                        status, reason_code, message, metrics_json, duration_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        finding_id,
                        str(validation_run.run_id),
                        finding.check_name,
                        finding.check_type,
                        finding.severity.value,
                        finding.status.value,
                        finding.reason_code.value if finding.reason_code else None,
                        finding.message,
                        json.dumps(finding.metrics),
                        finding.duration_ms,
                    ],
                )
            logger.info(
                "Validation run %s successfully persisted to audit ledger.",
                validation_run.run_id,
            )
        finally:
            con.close()
