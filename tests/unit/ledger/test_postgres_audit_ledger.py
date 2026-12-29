from __future__ import annotations

from collections import deque
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, Run, ScanScope
from datapulse.core.common import CheckStatus, Severity
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository


class _Cursor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []
        self._fetch: deque[tuple[Any, ...]] = deque()

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        self.calls.append((sql, params))

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._fetch.popleft() if self._fetch else None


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
        PostgresAuditLedgerRepository(
            "postgresql://db", schema_name="ledger; DROP TABLE x"
        )


def test_record_validation_run_uses_aligned_table_names_and_commits() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("scanner_user",)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )
    run = _run()

    repo.record_validation_run(run)

    sql_calls = [sql for sql, _params in conn.cur.calls]
    assert any("datapulse_audit.validation_run" in sql for sql in sql_calls)
    assert any("datapulse_audit.check_result" in sql for sql in sql_calls)
    assert conn.cur.calls[0] == ("SELECT session_user", None)
    assert conn.cur.calls[1][1][-2] == "scanner_user"
    assert conn.commits == 1


def test_record_validation_run_persists_readable_scan_scope() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("scanner_user",)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db", connection_factory=lambda _: conn
    )
    scope = ScanScope(
        mkv_number="mkv-1042", request_ids=(), request_id_column="request_id"
    )
    run = _run().model_copy(update={"scan_scope": scope})

    repo.record_validation_run(run)

    assert conn.cur.calls[1][1][-1] == scope.model_dump_json()


@pytest.mark.parametrize(("migrated", "should_fail"), [(True, False), (False, True)])
def test_scanner_requires_current_ledger_schema(
    migrated: bool, should_fail: bool
) -> None:
    conn = _Connection()
    conn.cur._fetch = deque([(migrated,)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db", connection_factory=lambda _: conn
    )
    if should_fail:
        with pytest.raises(
            CheckConfigurationError, match="Contact the ledger operator"
        ):
            repo.require_scanner_schema()
    else:
        repo.require_scanner_schema()


def test_record_validation_run_rejects_profile_changed_during_run() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("scanner_user",), ("b" * 64,)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )
    run = _run().model_copy(
        update={"profile_name": "stability", "profile_sha256": "a" * 64}
    )

    with pytest.raises(CheckExecutionError, match="profile changed during the run"):
        repo.record_validation_run(run)

    assert not any(
        "INSERT INTO datapulse_audit.validation_run" in sql
        for sql, _params in conn.cur.calls
    )
    assert conn.commits == 0


def test_record_validation_run_serializes_baseline_advisory_lock() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("scanner_user",), (0,)])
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
    assert any("append_schema_baseline" in sql for sql in sql_calls)


def test_explicit_schema_migration_executes_postgres_ddl_and_commits() -> None:
    conn = _Connection()
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    repo.migrate_schema()

    sql_calls = [sql for sql, _params in conn.cur.calls]
    assert any("CREATE TABLE IF NOT EXISTS validation_run" in sql for sql in sql_calls)
    assert any("append_schema_baseline" in sql for sql in sql_calls)
    assert any("active_scanner_profile" in sql for sql in sql_calls)
    assert any("ledger_identity" in sql for sql in sql_calls)
    migration_scripts = [
        sql for sql in sql_calls if sql.startswith("-- DataPulse audit ledger schema")
    ]
    assert len(migration_scripts) == 4
    assert all(
        f"version {version}" in script
        for version, script in enumerate(migration_scripts, start=1)
    )
    assert "VALUES (3, 'stable shared-ledger identity marker')" in migration_scripts[2]
    assert "scan_scope_json" in migration_scripts[3]
    assert conn.commits == 4


def test_set_ledger_identity_claims_or_confirms_identity() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("shared-prod",)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    repo.set_ledger_identity("shared-prod")

    sql = conn.cur.calls[0][0]
    assert "existing.ledger_id = 'unassigned'" in sql
    assert "existing.ledger_id = EXCLUDED.ledger_id" in sql
    assert "RETURNING ledger_id" in sql
    assert conn.commits == 1


def test_set_ledger_identity_rejects_reassignment() -> None:
    conn = _Connection()
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    with pytest.raises(CheckConfigurationError, match="different approved identity"):
        repo.set_ledger_identity("shared-prod")

    assert conn.commits == 1


def test_ledger_identity_state_reads_server_before_identity_migration() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([(None,), ("datapulse", 5432)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    assert repo.ledger_identity_state() == (None, "datapulse", 5432)


def test_ledger_identity_reads_live_postgres_identity() -> None:
    conn = _Connection()
    conn.cur._fetch = deque(
        [("datapulse_audit.ledger_identity",), ("shared-prod", "datapulse", 5432)]
    )
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    assert repo.ledger_identity() == ("shared-prod", "datapulse", 5432)


def test_active_profile_hash_is_loaded_from_postgres() -> None:
    conn = _Connection()
    conn.cur._fetch = deque([("a" * 64,)])
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    assert repo.active_profile_sha256("stability") == "a" * 64


def test_profile_activation_uses_database_controlled_function() -> None:
    conn = _Connection()
    repo = PostgresAuditLedgerRepository(
        "postgresql://db",
        connection_factory=lambda _dsn: conn,
    )

    repo.activate_scanner_profile("stability", "a" * 64, "commit-123")

    assert "activate_scanner_profile" in conn.cur.calls[0][0]
    assert conn.cur.calls[0][1] == ("stability", "a" * 64, "commit-123")
    assert conn.commits == 1


def test_profile_activation_rejects_invalid_hash() -> None:
    repo = PostgresAuditLedgerRepository("postgresql://db")

    with pytest.raises(CheckConfigurationError, match="SHA-256"):
        repo.activate_scanner_profile("stability", "invalid", "commit-123")
