"""Persistent audit trail repository using SQLite for historical quality gate tracking."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone, UTC
from pathlib import Path

from datapulse.core.check_result import Run

logger = logging.getLogger(__name__)

# STRICT tables (type enforcement) require SQLite 3.37+.
_MIN_SQLITE_VERSION: tuple[int, int, int] = (3, 37, 0)

_DDL: str = """
CREATE TABLE IF NOT EXISTS validation_runs (
    run_id         TEXT PRIMARY KEY NOT NULL,
    suite_name     TEXT NOT NULL,
    dataset_name   TEXT NOT NULL,
    spec_sha256    TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    finished_at    TEXT NOT NULL,
    overall_status TEXT NOT NULL,
    exit_code      TEXT NOT NULL,
    total_checks   INTEGER NOT NULL CHECK (total_checks >= 0)
) STRICT;

CREATE TABLE IF NOT EXISTS check_findings (
    finding_id   TEXT PRIMARY KEY NOT NULL,
    run_id       TEXT NOT NULL REFERENCES validation_runs(run_id),
    check_name   TEXT NOT NULL,
    check_type   TEXT NOT NULL,
    severity     TEXT NOT NULL,
    status       TEXT NOT NULL,
    reason_code  TEXT,
    message      TEXT NOT NULL,
    metrics_json TEXT,
    duration_ms  INTEGER NOT NULL CHECK (duration_ms >= 0)
) STRICT;

-- Foreign-key columns are not indexed automatically in SQLite; without this,
-- "all findings for run X" scans the whole findings table.
CREATE INDEX IF NOT EXISTS idx_findings_run_id ON check_findings(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_dataset_started
    ON validation_runs(dataset_name, started_at);

-- Enforce append-only at the database layer instead of by convention.
CREATE TRIGGER IF NOT EXISTS validation_runs_no_update
BEFORE UPDATE ON validation_runs
BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END;

CREATE TRIGGER IF NOT EXISTS validation_runs_no_delete
BEFORE DELETE ON validation_runs
BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END;

CREATE TRIGGER IF NOT EXISTS check_findings_no_update
BEFORE UPDATE ON check_findings
BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END;

CREATE TRIGGER IF NOT EXISTS check_findings_no_delete
BEFORE DELETE ON check_findings
BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END;
"""


def _to_utc_iso(moment: datetime) -> str:
    """Normalize a datetime to a fixed-width UTC ISO-8601 string.

    SQLite has no native timestamp type, so ordering and range queries rely on
    lexicographic string comparison. That only works if every value shares one
    timezone and one format. Naive datetimes are assumed to already be UTC.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


class QualityGateAuditLedgerRepository:
    """Manages append-only persistence of validation runs and individual check findings."""

    def __init__(
        self, database_path: Path | str = "datapulse_audit_ledger.sqlite3"
    ) -> None:
        if sqlite3.sqlite_version_info < _MIN_SQLITE_VERSION:
            raise RuntimeError(
                f"SQLite {sqlite3.sqlite_version} is too old; "
                "audit ledger needs 3.37+ for STRICT tables."
            )
        path = Path(database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path: str = str(path)
        self._initialize_ledger_tables()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a connection with per-connection safety settings, always closing it."""
        # timeout makes a writer wait for a competing lock instead of failing instantly.
        con = sqlite3.connect(self.database_path, timeout=5.0)
        try:
            # SQLite ignores FOREIGN KEY clauses unless this is enabled on EVERY connection.
            con.execute("PRAGMA foreign_keys = ON;")
            yield con
        finally:
            con.close()

    def _initialize_ledger_tables(self) -> None:
        """Create append-only relational audit tables if they do not already exist."""
        with self._connection() as con:
            # WAL lets readers query the ledger while a run is being written.
            # The setting is stored in the database file, so it persists.
            con.execute("PRAGMA journal_mode = WAL;")
            con.executescript(_DDL)

    def record_validation_run(self, validation_run: Run) -> None:
        """Persist a completed validation run and all constituent check results atomically."""
        run_id: str = str(validation_run.run_id)

        finding_rows: list[tuple[object, ...]] = [
            (
                f"{run_id}_{index}",
                run_id,
                finding.check_name,
                finding.check_type,
                finding.severity.value,
                finding.status.value,
                finding.reason_code.value if finding.reason_code else None,
                finding.message,
                # default=str: one exotic metric value must not abort the audit write.
                json.dumps(finding.metrics, sort_keys=True, default=str),
                finding.duration_ms,
            )
            for index, finding in enumerate(validation_run.results)
        ]

        try:
            with self._connection() as con:
                # `with con` = one transaction: commit on success, rollback on any
                # exception, so a run never lands without all of its findings.
                with con:
                    con.execute(
                        """
                        INSERT INTO validation_runs (
                            run_id, suite_name, dataset_name, spec_sha256,
                            started_at, finished_at, overall_status, exit_code, total_checks
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            run_id,
                            validation_run.suite_name,
                            validation_run.dataset_name,
                            validation_run.spec_sha256,
                            _to_utc_iso(validation_run.started_at),
                            _to_utc_iso(validation_run.finished_at),
                            validation_run.overall_status.value,
                            validation_run.exit_code.value,
                            len(finding_rows),
                        ),
                    )
                    con.executemany(
                        """
                        INSERT INTO check_findings (
                            finding_id, run_id, check_name, check_type, severity,
                            status, reason_code, message, metrics_json, duration_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        finding_rows,
                    )
        except sqlite3.IntegrityError:
            logger.exception(
                "Audit ledger rejected run %s (duplicate or constraint).", run_id
            )
            raise

        logger.info("Validation run %s successfully persisted to audit ledger.", run_id)
