"""Persistent audit trail (SQLite): runs, check results, schema baselines, drift events.

schema.sql is the single source of truth for table structure. This repository applies
it, then writes each run (plus any new baseline and drift events) in ONE transaction.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datapulse.core.check_result import Run
from datapulse.core.events import AuditLedgerEvent
from datapulse.core.events import AuditLedgerLogField as LogField
from datapulse.core.schema_baseline import BaselineOrigin, DriftEvent, SchemaBaseline

# Module-level logger only. The entrypoint calls configure_logging() once and these
# records propagate to its JSON handler; a library module must never attach handlers.
#
# Logging contract for this module:
#  - Event names come from AuditLedgerEvent, structured keys from AuditLedgerLogField
#    (both in datapulse.core.events). No ad-hoc string keys, so a typo cannot silently
#    create a new, unindexed field.
#  - Operational facts only (ids, counts, versions, timings). Finding messages and metrics
#    are audit payload: they live in the ledger and are NEVER copied into the log stream
#    (they can contain data values).
#  - Success is logged only AFTER the transaction commits.
logger = logging.getLogger(__name__)

# STRICT tables (type enforcement) require SQLite 3.37+.
_MIN_SQLITE_VERSION: tuple[int, int, int] = (3, 37, 0)
_SCHEMA_VERSION: int = 1
_SCHEMA_PATH: Path = Path(__file__).with_name("ledger_schema.sql")


class BaselineConflictError(RuntimeError):
    """Another writer advanced this dataset's baseline history before this write landed."""


def _to_utc_iso(moment: datetime) -> str:
    """Normalize a datetime to a fixed-width (32 char) UTC ISO-8601 string.

    SQLite has no native timestamp type, so ordering relies on lexicographic comparison.
    That only works if every value shares one timezone and one format. Naive datetimes
    are assumed to already be UTC.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _json_safe(value: Any) -> Any:
    """Replace NaN/Infinity with None, recursively.

    They serialize to invalid JSON, which the json_valid() CHECK would reject, aborting
    the whole transaction and losing the audit row for an otherwise valid run.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _dumps(value: Any) -> str:
    # default=str: one exotic value must not abort the audit write.
    return json.dumps(_json_safe(value), sort_keys=True, default=str, allow_nan=False)


class QualityGateAuditLedgerRepository:
    """Append-only persistence of runs, findings, baselines and drift events."""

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
        self._migrate()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a connection with per-connection safety settings, always closing it."""
        # isolation_level=None = autocommit: transactions are explicit BEGIN/COMMIT in
        # our code, never implicit side effects of the sqlite3 module.
        # timeout makes a writer wait for a competing lock instead of failing instantly.
        con = sqlite3.connect(self.database_path, timeout=5.0, isolation_level=None)
        try:
            # Neither setting is stored in the database file; both are needed per connection.
            con.execute("PRAGMA foreign_keys = ON;")
            # Makes INSERT OR REPLACE fire the append-only delete triggers.
            con.execute("PRAGMA recursive_triggers = ON;")
            yield con
        finally:
            con.close()

    @contextmanager
    def _write_transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """One atomic write: BEGIN IMMEDIATE, COMMIT on success, ROLLBACK on any exception."""
        # IMMEDIATE takes the write lock now, so reads inside the block (e.g. the latest
        # baseline version) cannot be invalidated by another writer before we commit.
        with self._connection() as con:
            con.execute("BEGIN IMMEDIATE;")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK;")
                raise
            con.execute("COMMIT;")

    def _migrate(self) -> None:
        """Apply schema.sql once, atomically, guarded by PRAGMA user_version."""
        with self._connection() as con:
            # WAL lets readers query while a run is being written; persists in the file.
            # Cannot be changed inside a transaction, so it runs first.
            con.execute("PRAGMA journal_mode = WAL;")
            current = con.execute("PRAGMA user_version;").fetchone()[0]
            if current == _SCHEMA_VERSION:
                logger.debug(
                    "Ledger schema already current.",
                    extra={
                        "event": AuditLedgerEvent.MIGRATION_SKIPPED,
                        LogField.SCHEMA_VERSION: current,
                    },
                )
                return
            if current != 0:
                raise RuntimeError(
                    f"Ledger schema version {current} is unsupported "
                    f"(this build expects {_SCHEMA_VERSION})."
                )
            try:
                con.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            except sqlite3.Error as exc:
                if con.in_transaction:
                    con.execute("ROLLBACK;")
                # Lost a race: another process finished the same migration first.
                if con.execute("PRAGMA user_version;").fetchone()[0] != _SCHEMA_VERSION:
                    logger.error(
                        "Ledger migration failed and was rolled back.",
                        extra={
                            "event": AuditLedgerEvent.MIGRATION_FAILED,
                            LogField.SCHEMA_VERSION: _SCHEMA_VERSION,
                            LogField.ERROR_TYPE: type(exc).__name__,
                        },
                        exc_info=True,
                    )
                    raise
                logger.info(
                    "Ledger migration was completed by another process.",
                    extra={
                        "event": AuditLedgerEvent.MIGRATION_RACE_LOST,
                        LogField.SCHEMA_VERSION: _SCHEMA_VERSION,
                    },
                )
            else:
                logger.info(
                    "Ledger schema applied.",
                    extra={
                        "event": AuditLedgerEvent.MIGRATION_APPLIED,
                        LogField.SCHEMA_VERSION: _SCHEMA_VERSION,
                        LogField.DATABASE_PATH: self.database_path,
                    },
                )

    def latest_baseline(self, dataset_name: str) -> SchemaBaseline | None:
        """Return the highest-version baseline for a dataset, or None on a first run."""
        with self._connection() as con:
            row = con.execute(
                """
                SELECT dataset_name, version, origin, columns_json,
                       created_at, created_by, source_run_id
                FROM schema_baseline
                WHERE dataset_name = ?
                ORDER BY version DESC
                LIMIT 1;
                """,
                (dataset_name,),
            ).fetchone()
        logger.debug(
            "Baseline lookup completed.",
            extra={
                "event": AuditLedgerEvent.BASELINE_LOADED,
                LogField.DATASET: dataset_name,
                LogField.FOUND: row is not None,
                LogField.BASELINE_VERSION: row[1] if row is not None else None,
            },
        )
        if row is None:
            return None
        return SchemaBaseline(
            dataset_name=row[0],
            version=row[1],
            origin=BaselineOrigin(row[2]),
            columns=json.loads(row[3]),
            created_at=row[4],
            created_by=row[5],
            source_run_id=row[6],
        )

    @staticmethod
    def _bind_baseline(
        run: Run, baseline: SchemaBaseline | None
    ) -> SchemaBaseline | None:
        """Validate a first-run baseline against its run and stamp its provenance."""
        if baseline is None:
            return None
        if baseline.dataset_name != run.dataset_name:
            raise ValueError(
                f"Baseline dataset {baseline.dataset_name!r} != run dataset {run.dataset_name!r}."
            )
        if baseline.source_run_id not in (None, run.run_id):
            raise ValueError(
                "Baseline source_run_id does not match the run being recorded."
            )
        # The run that created the baseline IS its provenance; run_id only exists once
        # the Run is built, so it is attached here rather than by the profiler.
        return baseline.model_copy(update={"source_run_id": run.run_id})

    def record_validation_run(
        self,
        validation_run: Run,
        *,
        new_baseline: SchemaBaseline | None = None,
        drift_events: Sequence[DriftEvent] = (),
    ) -> None:
        """Persist run + findings (+ optional new baseline and drift events) atomically.

        Insert order is dictated by immediate foreign keys:
        run -> baseline (source_run_id) -> check_result -> drift_event.

        Raises:
            BaselineConflictError: another writer created/advanced the baseline first;
                nothing is written, so the caller can re-run against the winner.
        """
        run_id = str(validation_run.run_id)
        baseline = self._bind_baseline(validation_run, new_baseline)

        for event in drift_events:
            if event.run_id != validation_run.run_id:
                raise ValueError(
                    "DriftEvent.run_id does not match the run being recorded."
                )

        finding_rows = [
            (
                run_id,
                f.check_name,
                f.check_type,
                f.severity.value,
                f.status.value,
                f.reason_code.value if f.reason_code else None,
                f.message,
                _dumps(f.metrics),
                f.duration_ms,
            )
            for f in validation_run.results
        ]
        drift_rows = [
            (
                run_id,
                validation_run.dataset_name,
                e.check_name,
                e.column_name,
                e.metric,
                e.observed,
                e.threshold,
                e.baseline_version,
            )
            for e in drift_events
        ]

        # Shared identifiers attached to every record of this write, so one run_id query
        # in the log collector returns the full story.
        log_context: dict[str, object] = {
            LogField.RUN_ID: run_id,
            LogField.DATASET: validation_run.dataset_name,
            LogField.SUITE: validation_run.suite_name,
        }
        write_started = time.perf_counter()

        try:
            with self._write_transaction() as con:
                if baseline is not None:
                    latest = con.execute(
                        "SELECT MAX(version) FROM schema_baseline WHERE dataset_name = ?;",
                        (baseline.dataset_name,),
                    ).fetchone()[0]
                    # Contiguous history: a concurrent first run would otherwise also write v1.
                    if baseline.version != (latest or 0) + 1:
                        raise BaselineConflictError(
                            f"Baseline v{baseline.version} for {baseline.dataset_name!r} "
                            f"cannot follow latest v{latest}."
                        )

                con.execute(
                    """
                    INSERT INTO run (
                        run_id, suite_name, dataset_name, spec_sha256,
                        started_at, finished_at, overall_status, exit_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        validation_run.suite_name,
                        validation_run.dataset_name,
                        validation_run.spec_sha256,
                        _to_utc_iso(validation_run.started_at),
                        _to_utc_iso(validation_run.finished_at),
                        validation_run.overall_status.value,
                        validation_run.posix_exit_code,
                    ),
                )
                if baseline is not None:
                    con.execute(
                        """
                        INSERT INTO schema_baseline (
                            dataset_name, version, origin, columns_json,
                            created_at, created_by, source_run_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            baseline.dataset_name,
                            baseline.version,
                            baseline.origin.value,
                            _dumps(
                                [c.model_dump(mode="json") for c in baseline.columns]
                            ),
                            _to_utc_iso(baseline.created_at),
                            baseline.created_by,
                            run_id,
                        ),
                    )
                con.executemany(
                    """
                    INSERT INTO check_result (
                        run_id, check_name, check_type, severity, status,
                        reason_code, message, metrics_json, duration_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    finding_rows,
                )
                if drift_rows:
                    con.executemany(
                        """
                        INSERT INTO drift_event (
                            run_id, dataset_name, check_name, column_name,
                            metric, observed, threshold, baseline_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        drift_rows,
                    )
        except BaselineConflictError:
            # Expected under concurrency, not a bug: a warning with the facts, no traceback.
            logger.warning(
                "Baseline conflict; run was not written.",
                extra={
                    "event": AuditLedgerEvent.BASELINE_CONFLICT,
                    **log_context,
                    LogField.BASELINE_VERSION: baseline.version if baseline else None,
                },
            )
            raise
        except sqlite3.Error as exc:
            # Covers constraint violations AND operational faults such as lock timeouts
            # ("database is locked"). error_type lets collectors aggregate by exception
            # class; the traceback carries the SQLite message.
            logger.error(
                "Audit ledger write failed; transaction rolled back.",
                extra={
                    "event": AuditLedgerEvent.WRITE_FAILED,
                    **log_context,
                    LogField.ERROR_TYPE: type(exc).__name__,
                },
                exc_info=True,
            )
            raise

        # Reached only after COMMIT: these lines never claim durability that did not happen.
        if baseline is not None:
            logger.info(
                "Baseline created.",
                extra={
                    "event": AuditLedgerEvent.BASELINE_CREATED,
                    **log_context,
                    LogField.BASELINE_VERSION: baseline.version,
                    LogField.BASELINE_ORIGIN: baseline.origin.value,
                    LogField.COLUMN_COUNT: len(baseline.columns),
                },
            )
        logger.info(
            "Validation run persisted.",
            extra={
                "event": AuditLedgerEvent.RUN_PERSISTED,
                **log_context,
                LogField.EXIT_CODE: validation_run.posix_exit_code,
                LogField.FINDING_COUNT: len(finding_rows),
                LogField.DRIFT_EVENT_COUNT: len(drift_rows),
                LogField.DURATION_MS: round(
                    (time.perf_counter() - write_started) * 1000
                ),
            },
        )
