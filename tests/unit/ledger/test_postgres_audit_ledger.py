from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, Severity
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository


class _Cursor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []
        self._fetch: list[Any] = []

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        self.calls.append((sql, params))

    def fetchone(self) -> tuple[Any, ...] | None:
        return tuple(self._fetch) if self._fetch else None


class _Connection(AbstractContextManager["_Connection"]):
    def __init__(self) -> None:
        self.cur = _Cursor()
        self.commits = 0

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def cursor(self) -> _Cursor:
        return self.cur

    def commit(self) -> None:
        self.commits += 1


def _run() -> Run:
    start = datetime(2026, 12, 14, tzinfo=UTC)
    return Run.from_results(
        suite_name="suite",
        dataset_name="dataset",
        environment="DEV",
        catalog="LOCAL",
        spec_sha256="a" * 64,
        started_at=start,
        finished_at=start + timedelta(seconds=1),
        results=(
            CheckResult(
                check_name="row_count",
                check_type="row_count",
                severity=Severity.CRITICAL,
                status=CheckStatus.PASSED,
                reason_code=None,
                message="passed",
                metrics={},
                duration_ms=1,
            ),
        ),
    )


def test_constructor_rejects_invalid_schema_name() -> None:
    with pytest.raises(CheckConfigurationError):
        PostgresAuditLedgerRepository("postgresql://db", schema_name="ledger; DROP TABLE x")


def test_record_validation_run_uses_aligned_table_names_and_commits() -> None:
    conn = _Connection()
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )
    run = _run()

    repo.record_validation_run(run)

    sql_calls = [sql for sql, _params in conn.cur.calls]
    assert any("datapulse_audit.validation_run" in sql for sql in sql_calls)
    assert any("datapulse_audit.check_result" in sql for sql in sql_calls)
    assert conn.commits == 1


def test_record_validation_run_serializes_baseline_advisory_lock() -> None:
    conn = _Connection()
    conn.cur._fetch = [0]
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )
    run = _run()
    baseline = SchemaBaseline(
        dataset_name="dataset",
        environment="DEV",
        catalog="LOCAL",
        version=1,
        origin=BaselineOrigin.AUTO_FIRST_RUN,
        columns=(ColumnSchema(name="id", dtype="INTEGER", stats={}),),
        created_at=datetime(2026, 12, 14, tzinfo=UTC),
        created_by="test",
    )

    repo.record_validation_run(run, new_baseline=baseline)

    sql_calls = [sql for sql, _params in conn.cur.calls]
    assert any("pg_advisory_xact_lock" in sql for sql in sql_calls)


def test_explicit_schema_migration_executes_postgres_ddl_and_commits() -> None:
    conn = _Connection()
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    repo.migrate_schema()

    sql_calls = [sql for sql, _params in conn.cur.calls]
    assert any("CREATE TABLE IF NOT EXISTS validation_run" in sql for sql in sql_calls)
    assert conn.commits == 1
