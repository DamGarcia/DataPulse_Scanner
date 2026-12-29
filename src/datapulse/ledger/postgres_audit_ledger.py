from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.schema_baseline import DriftEvent, SchemaBaseline
from datapulse.ledger.audit_ledger import BaselineConflictError

_DB_SETTING_KEYS = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT")


def _sanitize_json_value(value: Any) -> Any:
    """Replace non-finite floats before JSONB or TEXT serialization."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value


def _to_iso_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return datetime.now(UTC).isoformat()


def resolve_postgres_dsn(
    postgres_dsn: str | None,
    *,
    env_file: Path = Path(".env"),
) -> str | None:
    """Resolve a DSN from an explicit value, process environment, or local env file."""
    if postgres_dsn and postgres_dsn.strip():
        return postgres_dsn.strip()

    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    configured_dsn = os.environ.get("DATAPULSE_POSTGRES_DSN") or file_values.get(
        "DATAPULSE_POSTGRES_DSN"
    )
    if configured_dsn and configured_dsn.strip():
        return configured_dsn.strip()

    settings: dict[str, str] = {}
    for key in _DB_SETTING_KEYS:
        value = os.environ.get(key) or file_values.get(key)
        if value:
            settings[key] = value
    if not settings:
        return None

    missing = [key for key in _DB_SETTING_KEYS if key not in settings]
    if missing:
        raise CheckConfigurationError(
            "PostgreSQL connection settings are incomplete; missing "
            + ", ".join(missing)
            + "."
        )

    try:
        port = int(settings["DB_PORT"] or "")
    except ValueError as exc:
        raise CheckConfigurationError(
            "DB_PORT must be an integer from 1 to 65535."
        ) from exc
    if not 1 <= port <= 65535:
        raise CheckConfigurationError("DB_PORT must be an integer from 1 to 65535.")

    from psycopg.conninfo import make_conninfo

    return make_conninfo(
        host=settings["DB_HOST"],
        dbname=settings["DB_NAME"],
        user=settings["DB_USER"],
        password=settings["DB_PASSWORD"],
        port=port,
    )


class PostgresAuditLedgerRepository:
    """PostgreSQL-backed ledger repository sharing run, baseline, check, and drift state."""

    def __init__(
        self,
        dsn: str,
        *,
        connection_factory: Callable[[str], Any] | None = None,
        schema_name: str = "datapulse_audit",
    ) -> None:
        if not dsn or not dsn.strip():
            raise CheckConfigurationError(
                "PostgreSQL DSN/connection string must be non-empty."
            )
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema_name) is None:
            raise CheckConfigurationError("Invalid PostgreSQL schema_name.")
        self.dsn = dsn.strip()
        self.schema_name = schema_name
        self._connection_factory = connection_factory

    def _connect(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory(self.dsn)
        try:
            import psycopg
        except ImportError as exc:
            raise CheckConfigurationError(
                "psycopg is required for PostgresAuditLedgerRepository."
            ) from exc
        return psycopg.connect(self.dsn)

    def migrate_schema(self) -> None:
        """Apply all packaged PostgreSQL migrations explicitly and in order."""
        migration_paths = (
            Path(__file__).with_name("ledger_schema.sql"),
            Path(__file__).with_name("ledger_schema_v2.sql"),
            Path(__file__).with_name("ledger_schema_v3.sql"),
            Path(__file__).with_name("ledger_schema_v4.sql"),
        )
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    for migration_path in migration_paths:
                        cur.execute(migration_path.read_text(encoding="utf-8"))
                        conn.commit()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to migrate PostgreSQL audit ledger: {exc}"
            ) from exc

    def require_scanner_schema(self) -> None:
        """Require the migration needed for auditable scanner runs."""
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        f"SELECT EXISTS (SELECT 1 FROM {self.schema_name}.schema_migration "
                        "WHERE version = 4)"
                    )
                    row = cur.fetchone()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                "Unable to verify the audit ledger schema version."
            ) from exc
        if not row or row[0] is not True:
            raise CheckConfigurationError(
                "The audit ledger requires migration. Contact the ledger operator to run "
                "'datapulse ledger migrate', then restart the scanner."
            )

    def set_ledger_identity(self, ledger_id: str) -> None:
        """Claim an unassigned identity or confirm the existing identity."""
        if not ledger_id or not ledger_id.strip():
            raise CheckConfigurationError("ledger_id must be non-empty.")
        claimed = False
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        f"""
                        INSERT INTO {self.schema_name}.ledger_identity AS existing
                            (singleton, ledger_id)
                        VALUES (TRUE, %s)
                        ON CONFLICT (singleton)
                        DO UPDATE SET ledger_id = EXCLUDED.ledger_id,
                                      declared_at = now()
                        WHERE existing.ledger_id = 'unassigned'
                           OR existing.ledger_id = EXCLUDED.ledger_id
                        RETURNING ledger_id
                        """,
                        (ledger_id.strip(),),
                    )
                    claimed = cur.fetchone() is not None
                    conn.commit()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                "Failed to set PostgreSQL ledger identity."
            ) from exc
        if not claimed:
            raise CheckConfigurationError(
                "PostgreSQL ledger already has a different approved identity."
            )

    def ledger_identity_state(self) -> tuple[str | None, str, int | None]:
        """Read the database identity and the marker when its schema is migrated."""
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        "SELECT to_regclass(%s)",
                        (f"{self.schema_name}.ledger_identity",),
                    )
                    relation = cur.fetchone()
                    if relation is None or relation[0] is None:
                        cur.execute("SELECT current_database(), inet_server_port()")
                        row = cur.fetchone()
                        if not row:
                            raise CheckExecutionError(
                                "PostgreSQL server identity is unavailable."
                            )
                        return (
                            None,
                            str(row[0]).strip(),
                            int(row[1]) if row[1] is not None else None,
                        )
                    cur.execute(
                        f"""
                        SELECT i.ledger_id,
                               current_database(),
                               inet_server_port()
                        FROM {self.schema_name}.ledger_identity i
                        WHERE i.singleton = TRUE
                        """
                    )
                    row = cur.fetchone()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                "Failed to read PostgreSQL ledger identity."
            ) from exc
        if not row:
            raise CheckExecutionError("PostgreSQL ledger identity marker is missing.")
        return (
            str(row[0]).strip(),
            str(row[1]).strip(),
            int(row[2]) if row[2] is not None else None,
        )

    def ledger_identity(self) -> tuple[str, str, int | None]:
        """Read the stable ledger marker and current server/database identity."""
        ledger_id, database, port = self.ledger_identity_state()
        if ledger_id is None:
            raise CheckExecutionError("PostgreSQL ledger identity marker is missing.")
        return ledger_id, database, port

    def latest_baseline(
        self,
        dataset_name: str,
        *,
        environment: str,
        catalog: str,
        source_relation: str | None = None,
    ) -> SchemaBaseline | None:
        """Return the highest-version SchemaBaseline recorded for `dataset_name`, if any."""
        if not dataset_name or not dataset_name.strip():
            return None

        sql = f"""
            SELECT payload_json
            FROM {self.schema_name}.schema_baseline
            WHERE dataset_name = %s
              AND environment = %s
              AND catalog = %s
              AND source_relation = %s
            ORDER BY version DESC
            LIMIT 1
        """
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        sql,
                        (
                            dataset_name.strip(),
                            environment.upper(),
                            catalog.strip(),
                            source_relation or "",
                        ),
                    )
                    row = cur.fetchone()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to query latest baseline from PostgreSQL ledger: {exc}"
            ) from exc

        if not row or not row[0]:
            return None
        payload = json.loads(row[0]) if isinstance(row[0], str) else row[0]
        return SchemaBaseline.model_validate(payload)

    def active_profile_sha256(self, profile_name: str) -> str | None:
        """Return the active SHA-256 for a version-controlled scanner profile."""
        sql = f"""
            SELECT content_sha256
            FROM {self.schema_name}.active_scanner_profile
            WHERE profile_name = %s
        """
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(sql, (profile_name,))
                    row = cur.fetchone()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to query active scanner profile from PostgreSQL ledger: {exc}"
            ) from exc
        return str(row[0]) if row and row[0] else None

    def activate_scanner_profile(
        self,
        profile_name: str,
        content_sha256: str,
        revision: str,
    ) -> None:
        """Publish an approved profile revision through the restricted PostgreSQL function."""
        if not profile_name or not profile_name.strip():
            raise CheckConfigurationError("profile_name must be non-empty.")
        if re.fullmatch(r"[0-9a-f]{64}", content_sha256) is None:
            raise CheckConfigurationError("content_sha256 must be a lowercase SHA-256.")
        if not revision or not revision.strip():
            raise CheckConfigurationError("revision must be non-empty.")
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        f"SELECT {self.schema_name}.activate_scanner_profile(%s, %s, %s)",
                        (profile_name.strip(), content_sha256, revision.strip()),
                    )
                    conn.commit()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to activate scanner profile in PostgreSQL ledger: {exc}"
            ) from exc

    def record_validation_run(
        self,
        validation_run: Run,
        *,
        new_baseline: SchemaBaseline | None = None,
        drift_events: Sequence[DriftEvent] = (),
    ) -> None:
        """Atomically persist run, optional new baseline, check results, and drift events."""
        run_id = str(validation_run.run_id)
        dataset_name = str(validation_run.dataset_name)
        started_at_str = _to_iso_timestamp(validation_run.started_at)
        finished_at_str = _to_iso_timestamp(validation_run.finished_at)
        status_val = getattr(
            validation_run.overall_status, "value", str(validation_run.overall_status)
        )
        exit_code_val = int(validation_run.posix_exit_code)
        source_relation = validation_run.source_relation or ""

        insert_run_sql = f"""
            INSERT INTO {self.schema_name}.validation_run (
                run_id, suite_name, dataset_name, spec_sha256,
                environment, catalog, started_at, finished_at,
                overall_status, exit_code, source_relation, source_version,
                comparison_relation, comparison_version, run_actor, profile_name,
                profile_sha256, writer_identity, scan_scope_json
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
            )
        """
        insert_baseline_sql = f"""
            SELECT {self.schema_name}.append_schema_baseline(
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
        """
        insert_check_sql = f"""
            INSERT INTO {self.schema_name}.check_result (
                run_id, dataset_name, environment, catalog, check_name, check_type, severity,
                status, reason_code, message, duration_ms, metrics_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        insert_drift_sql = f"""
            INSERT INTO {self.schema_name}.drift_event (
                run_id, dataset_name, environment, catalog, check_name, column_name,
                metric, observed, threshold, baseline_version, source_relation
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute("SELECT session_user")
                    writer_row = cur.fetchone()
                    writer_identity = (
                        str(writer_row[0]).strip()
                        if writer_row and writer_row[0] is not None
                        else ""
                    )
                    if not writer_identity:
                        raise CheckExecutionError(
                            "PostgreSQL session_user returned no writer identity."
                        )
                    if validation_run.profile_name is not None:
                        cur.execute(
                            f"SELECT content_sha256 FROM {self.schema_name}.active_scanner_profile "
                            "WHERE profile_name = %s",
                            (validation_run.profile_name,),
                        )
                        active_profile_row = cur.fetchone()
                        if (
                            not active_profile_row
                            or active_profile_row[0] != validation_run.profile_sha256
                        ):
                            raise CheckExecutionError(
                                "The approved scanner profile changed during the run; "
                                "the result was not persisted."
                            )
                    cur.execute(
                        insert_run_sql,
                        (
                            run_id,
                            validation_run.suite_name,
                            dataset_name,
                            validation_run.spec_sha256,
                            validation_run.environment,
                            validation_run.catalog,
                            started_at_str,
                            finished_at_str,
                            status_val,
                            exit_code_val,
                            source_relation,
                            validation_run.source_version,
                            validation_run.comparison_relation,
                            validation_run.comparison_version,
                            validation_run.run_actor,
                            validation_run.profile_name,
                            validation_run.profile_sha256,
                            writer_identity,
                            (
                                validation_run.scan_scope.model_dump_json()
                                if validation_run.scan_scope is not None
                                else None
                            ),
                        ),
                    )

                    if new_baseline is not None:
                        if (
                            new_baseline.source_relation
                            != validation_run.source_relation
                        ):
                            raise CheckExecutionError(
                                "SchemaBaseline.source_relation does not match Run.source_relation."
                            )
                        lineage_key = "|".join(
                            (
                                validation_run.environment,
                                validation_run.catalog,
                                dataset_name,
                                source_relation,
                            )
                        )
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtext(%s))",
                            (lineage_key,),
                        )
                        cur.execute(
                            f"SELECT COALESCE(MAX(version), 0) "
                            f"FROM {self.schema_name}.schema_baseline "
                            "WHERE dataset_name = %s AND environment = %s AND catalog = %s "
                            "AND source_relation = %s",
                            (
                                dataset_name,
                                validation_run.environment,
                                validation_run.catalog,
                                source_relation,
                            ),
                        )
                        current_max = int(cur.fetchone()[0])
                        expected_next = current_max + 1
                        if int(new_baseline.version) != expected_next:
                            raise BaselineConflictError(
                                f"Baseline version conflict for '{dataset_name}': "
                                f"expected {expected_next}, got {new_baseline.version}."
                            )
                        stamped = new_baseline.model_copy(
                            update={
                                "source_run_id": validation_run.run_id,
                                "source_relation": validation_run.source_relation,
                            }
                        )
                        cur.execute(
                            insert_baseline_sql,
                            (
                                dataset_name,
                                validation_run.environment,
                                validation_run.catalog,
                                source_relation,
                                int(stamped.version),
                                run_id,
                                stamped.created_by,
                                stamped.origin.value,
                                _to_iso_timestamp(stamped.created_at),
                                json.dumps(
                                    _sanitize_json_value(
                                        stamped.model_dump(mode="json")
                                    )
                                ),
                            ),
                        )

                    for item in validation_run.results:
                        assert isinstance(item, CheckResult)
                        item_status = getattr(item.status, "value", str(item.status))
                        item_severity = getattr(
                            item.severity, "value", str(item.severity)
                        )
                        item_reason = (
                            getattr(item.reason_code, "value", str(item.reason_code))
                            if item.reason_code is not None
                            else None
                        )
                        metrics_json = json.dumps(
                            _sanitize_json_value(dict(item.metrics or {}))
                        )
                        cur.execute(
                            insert_check_sql,
                            (
                                run_id,
                                dataset_name,
                                validation_run.environment,
                                validation_run.catalog,
                                item.check_name,
                                item.check_type,
                                item_severity,
                                item_status,
                                item_reason,
                                item.message,
                                int(item.duration_ms),
                                metrics_json,
                            ),
                        )

                    for event in drift_events:
                        if str(event.run_id) != run_id:
                            raise CheckExecutionError(
                                "DriftEvent.run_id does not match persisted Run.run_id."
                            )
                        cur.execute(
                            insert_drift_sql,
                            (
                                run_id,
                                dataset_name,
                                validation_run.environment,
                                validation_run.catalog,
                                event.check_name,
                                event.column_name,
                                event.metric,
                                float(event.observed),
                                float(event.threshold),
                                int(event.baseline_version),
                                source_relation,
                            ),
                        )
                    conn.commit()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except BaselineConflictError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to record validation run in PostgreSQL ledger: {exc}"
            ) from exc
