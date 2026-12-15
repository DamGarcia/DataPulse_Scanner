from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.schema_baseline import DriftEvent, SchemaBaseline
from datapulse.ledger.audit_ledger import BaselineConflictError


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats so JSONB/TEXT serialization never emits NaN/Infinity."""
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
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CheckConfigurationError(
                "psycopg is required for PostgresAuditLedgerRepository."
            ) from exc
        return psycopg.connect(self.dsn)

    def migrate_schema(self) -> None:
        """Apply the packaged PostgreSQL DDL explicitly and commit once."""
        schema_path = Path(__file__).with_name("ledger_schema.sql")
        ddl = schema_path.read_text(encoding="utf-8")
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(ddl)
                    conn.commit()
                finally:
                    if hasattr(cur, "close"):
                        cur.close()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to migrate PostgreSQL audit ledger: {exc}"
            ) from exc

    def latest_baseline(
        self,
        dataset_name: str,
        *,
        environment: str,
        catalog: str,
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
            ORDER BY version DESC
            LIMIT 1
        """
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(
                        sql,
                        (dataset_name.strip(), environment.upper(), catalog.strip()),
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

        insert_run_sql = f"""
            INSERT INTO {self.schema_name}.validation_run (
                run_id, suite_name, dataset_name, spec_sha256,
                environment, catalog, started_at, finished_at,
                overall_status, exit_code
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        insert_baseline_sql = f"""
            INSERT INTO {self.schema_name}.schema_baseline (
                dataset_name, environment, catalog, version, source_run_id, created_by,
                origin, created_at, payload_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                metric, observed, threshold, baseline_version
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        try:
            with self._connect() as conn:
                cur = conn.cursor()
                try:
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
                        ),
                    )

                    if new_baseline is not None:
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtext(%s))",
                            (dataset_name,),
                        )
                        cur.execute(
                            f"SELECT COALESCE(MAX(version), 0) FROM {self.schema_name}.schema_baseline "
                            "WHERE dataset_name = %s AND environment = %s AND catalog = %s",
                            (dataset_name, validation_run.environment, validation_run.catalog),
                        )
                        current_max = int(cur.fetchone()[0])
                        expected_next = current_max + 1
                        if int(new_baseline.version) != expected_next:
                            raise BaselineConflictError(
                                f"Baseline version conflict for '{dataset_name}': "
                                f"expected {expected_next}, got {new_baseline.version}."
                            )
                        stamped = new_baseline.model_copy(
                            update={"source_run_id": run_id}
                        )
                        cur.execute(
                            insert_baseline_sql,
                            (
                                dataset_name,
                                validation_run.environment,
                                validation_run.catalog,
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
