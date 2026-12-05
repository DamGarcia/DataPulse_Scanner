"""DataPulse Execution Engine: Orchestrates BaseCheck lifecycles across DuckDB."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import duckdb

from datapulse.core.baseline_profiler import build_first_run_baseline
from datapulse.core.baseline_store import BaselineStore
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.core.events import AuditLedgerEvent
from datapulse.core.events import AuditLedgerLogField as LogField
from datapulse.core.schema_baseline import DriftEvent, SchemaBaseline
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.execution.sources.duckdb_source import (
    DatabaseAuditRecord,
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
    _enforce_sql_policy,
    _resolve_approved_database_path,
    _verify_database_provenance,
    execute_with_timeout,
)
from datapulse.ledger.audit_ledger import (
    BaselineConflictError as LedgerBaselineConflictError,
)
from datapulse.ledger.audit_ledger import (
    QualityGateAuditLedgerRepository,
)
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.dataset_loader import DatasetLoaderRegistry
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CheckSpec,
    CrossTableComparisonCheckSpec,
    DuckDBDatasetSpec,
    PluginCheckSpec,
    SuiteSpec,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_MAX_BASELINE_CONFLICT_RETRIES = 3


class ExecutionEngine:
    """Core orchestration engine dispatching BaseCheck evaluators across their lifecycle."""

    def __init__(
        self,
        registry: CheckRegistry | None = None,
        loader_registry: DatasetLoaderRegistry | None = None,
        schema_baseline: SchemaBaseline | None = None,
        approved_values_by_check: Mapping[str, Iterable[str]] | None = None,
        *,
        baseline_store: BaselineStore | None = None,
        audit_ledger: QualityGateAuditLedgerRepository | None = None,
        baseline_created_by: str = "orchestrator_engine",
        sql_policy: SqlExecutionPolicy | None = None,
        author_trust_level: SqlAuthorTrustLevel = SqlAuthorTrustLevel.UNTRUSTED_USER,
        path_policy: DatabasePathPolicy | None = None,
        provenance_policy: DatabaseProvenancePolicy | None = None,
        source_producer: str | None = None,
        expected_sha256: str | None = None,
        audit_sink: Callable[[DatabaseAuditRecord], None] | None = None,
    ) -> None:
        self.registry: CheckRegistry = registry or CheckRegistry()
        self.loader_registry: DatasetLoaderRegistry = (
            loader_registry or DatasetLoaderRegistry()
        )
        self.schema_baseline: SchemaBaseline | None = schema_baseline
        self.baseline_store: BaselineStore | None = baseline_store
        self.audit_ledger: QualityGateAuditLedgerRepository | None = audit_ledger
        self.baseline_created_by: str = baseline_created_by
        self.approved_values_by_check: dict[str, tuple[str, ...]] = (
            {
                str(check_name): tuple(str(v) for v in values)
                for check_name, values in approved_values_by_check.items()
            }
            if approved_values_by_check is not None
            else {}
        )
        self.sql_policy: SqlExecutionPolicy = sql_policy or SqlExecutionPolicy()
        self.author_trust_level: SqlAuthorTrustLevel = author_trust_level
        self.path_policy: DatabasePathPolicy = path_policy or DatabasePathPolicy()
        self.provenance_policy: DatabaseProvenancePolicy = (
            provenance_policy or DatabaseProvenancePolicy()
        )
        self.source_producer: str | None = source_producer
        self.expected_sha256: str | None = expected_sha256
        self.audit_sink: Callable[[DatabaseAuditRecord], None] | None = audit_sink

    def _resolve_baseline(
        self,
        dataset_name: str,
        context: QualityGateExecutionContext,
    ) -> tuple[SchemaBaseline | None, bool]:
        """Resolve (baseline, is_newly_created) from explicit input, ledger/store, or profiler."""
        if self.schema_baseline is not None:
            return self.schema_baseline, False

        existing: SchemaBaseline | None = None
        if self.audit_ledger is not None:
            existing = self.audit_ledger.latest_baseline(dataset_name)
        elif self.baseline_store is not None:
            existing = self.baseline_store.get_latest(dataset_name)
            logger.debug(
                "Baseline lookup completed.",
                extra={
                    "event": AuditLedgerEvent.BASELINE_LOADED,
                    LogField.DATASET: dataset_name,
                    LogField.FOUND: existing is not None,
                    LogField.BASELINE_VERSION: (
                        existing.version if existing is not None else None
                    ),
                },
            )
        else:
            return None, False

        if existing is not None:
            return existing, False

        created = build_first_run_baseline(context, created_by=self.baseline_created_by)
        logger.info(
            "First-run baseline profiled.",
            extra={
                "event": AuditLedgerEvent.BASELINE_CREATED,
                LogField.DATASET: dataset_name,
                LogField.BASELINE_VERSION: created.version,
                LogField.BASELINE_ORIGIN: created.origin.value,
                LogField.COLUMN_COUNT: len(created.columns),
            },
        )
        return created, True

    def _build_runtime_deps(
        self,
        check_spec: CheckSpec,
        active_baseline: SchemaBaseline | None = None,
    ) -> dict[str, Any]:
        """Assemble runtime dependencies required by the target check specification."""
        deps: dict[str, Any] = {}
        effective_baseline = (
            active_baseline if active_baseline is not None else self.schema_baseline
        )
        if effective_baseline is not None:
            deps["schema_baseline"] = effective_baseline
        if isinstance(check_spec, CrossTableComparisonCheckSpec):
            approved = self.approved_values_by_check.get(check_spec.name)
            if approved is not None:
                deps["approved_values"] = approved
        return deps

    @staticmethod
    def _calculate_spec_hash(suite: SuiteSpec) -> str:
        """Compute deterministic SHA-256 signature of the executed SuiteSpec."""
        spec_dict: dict[str, Any] = suite.model_dump(mode="json")
        encoded_spec: bytes = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded_spec).hexdigest()

    @staticmethod
    def _extract_drift_events(
        run: Run,
        active_baseline: SchemaBaseline | None,
    ) -> list[DriftEvent]:
        """Convert drift items emitted in CheckResult.metrics into DriftEvent records."""
        if active_baseline is None:
            return []

        events: list[DriftEvent] = []
        for result in run.results:
            if result.status is not CheckStatus.FAILED:
                continue
            raw_items = result.metrics.get("drift_events")
            if not isinstance(raw_items, list):
                continue

            for item in raw_items:
                if not isinstance(item, Mapping):
                    continue
                column_name = item.get("column_name")
                metric = item.get("metric")
                observed = item.get("observed")
                threshold = item.get("threshold")
                baseline_version = item.get("baseline_version", active_baseline.version)

                if (
                    not isinstance(column_name, str)
                    or not column_name.strip()
                    or not isinstance(metric, str)
                    or not metric.strip()
                    or isinstance(observed, bool)
                    or not isinstance(observed, (int, float))
                    or isinstance(threshold, bool)
                    or not isinstance(threshold, (int, float))
                    or isinstance(baseline_version, bool)
                    or not isinstance(baseline_version, int)
                ):
                    continue

                events.append(
                    DriftEvent(
                        run_id=run.run_id,
                        check_name=result.check_name,
                        column_name=column_name,
                        metric=metric,
                        observed=float(observed),
                        threshold=float(threshold),
                        baseline_version=baseline_version,
                    )
                )
        return events

    def _enforce_pre_execution_policies(
        self,
        dataset_spec: BaseDatasetSpec,
        connection: duckdb.DuckDBPyConnection,
    ) -> None:
        """Enforce custom SQL trust/sandbox and external DuckDB policies before execution."""
        if not isinstance(dataset_spec, DuckDBDatasetSpec):
            return

        if dataset_spec.sql_query is not None and dataset_spec.sql_query.strip():
            _enforce_sql_policy(
                connection,
                policy=self.sql_policy,
                author_trust_level=self.author_trust_level,
                dataset_name=dataset_spec.name,
            )

        if dataset_spec.database is not None:
            resolved_db_path, pinned_fd = _resolve_approved_database_path(
                dataset_spec.database,
                path_policy=self.path_policy,
                read_only=dataset_spec.read_only,
            )
            try:
                _verify_database_provenance(
                    dataset_name=dataset_spec.name,
                    resolved_db_path=resolved_db_path,
                    pinned_fd=pinned_fd,
                    read_only=dataset_spec.read_only,
                    provenance_policy=self.provenance_policy,
                    source_producer=self.source_producer,
                    expected_sha256=self.expected_sha256,
                    audit_sink=self.audit_sink,
                )
            finally:
                os.close(pinned_fd)

    def _open_initialized_connection(
        self,
        suite: SuiteSpec,
        target_spec: BaseDatasetSpec,
        view_name: str,
    ) -> tuple[duckdb.DuckDBPyConnection, QualityGateExecutionContext]:
        """Open a fresh in-memory DuckDB connection, apply policies, and register the view."""
        connection = duckdb.connect(database=":memory:")
        try:
            self._enforce_pre_execution_policies(target_spec, connection)
            loader = self.loader_registry.get_loader(target_spec)
            loader.register_view(target_spec, connection, view_name)
            context = QualityGateExecutionContext.initialize_context(
                connection=connection,
                view_name=view_name,
                spec=suite,
                target_path=target_spec.name,
            )
            return connection, context
        except Exception:
            connection.close()
            raise

    def _evaluate_spec(
        self,
        check_spec: CheckSpec,
        context: QualityGateExecutionContext,
        active_baseline: SchemaBaseline | None = None,
    ) -> CheckResult:
        """Resolve, instantiate via `from_spec`, and execute one check lifecycle."""
        try:
            check_cls = self.registry.resolve(check_spec.type)
        except KeyError as exc:
            return CheckResult(
                check_name=check_spec.name,
                check_type=check_spec.type,
                severity=check_spec.severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.UNKNOWN_CHECK_TYPE,
                message=f"No check evaluator registered for type {check_spec.type!r}: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=0,
            )

        try:
            if not isinstance(check_cls, type) or not issubclass(check_cls, BaseCheck):
                raise TypeError(
                    f"Registered handler for {check_spec.type!r} must be a BaseCheck subclass, "
                    f"got {check_cls!r}."
                )

            evaluator = check_cls.from_spec(
                check_spec,
                **self._build_runtime_deps(check_spec, active_baseline=active_baseline),
            )
        except Exception as exc:
            reason = (
                ReasonCode.PLUGIN_LOAD_FAILED
                if isinstance(check_spec, PluginCheckSpec)
                else ReasonCode.ENGINE_ERROR
            )
            return CheckResult(
                check_name=check_spec.name,
                check_type=check_spec.type,
                severity=check_spec.severity,
                status=CheckStatus.ERROR,
                reason_code=reason,
                message=f"Failed to instantiate check {check_spec.name!r}: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=0,
            )

        return evaluator.evaluate(context)

    def _run_checks_once(
        self,
        suite: SuiteSpec,
        target_spec: BaseDatasetSpec,
        active_baseline: SchemaBaseline | None,
        *,
        fail_fast: bool,
    ) -> tuple[datetime, datetime, list[CheckResult]]:
        """Run a single evaluation pass over the target view and return timings + results."""
        started_at: datetime = datetime.now(UTC)
        view_name: str = f"view_{target_spec.name}"
        results: list[CheckResult] = []
        connection, context = self._open_initialized_connection(
            suite, target_spec, view_name
        )

        try:
            total_checks = len(suite.checks)
            for idx, spec in enumerate(suite.checks):
                check_start = time.monotonic()
                try:
                    result = execute_with_timeout(
                        connection,
                        lambda _con, s=spec, ctx=context: self._evaluate_spec(
                            s, ctx, active_baseline=active_baseline
                        ),
                        max_execution_seconds=self.sql_policy.max_execution_seconds,
                    )
                except duckdb.InterruptException as exc:
                    elapsed_ms = int((time.monotonic() - check_start) * 1000)
                    result = CheckResult(
                        check_name=spec.name,
                        check_type=spec.type,
                        severity=spec.severity,
                        status=CheckStatus.ERROR,
                        reason_code=ReasonCode.ENGINE_ERROR,
                        message=(
                            f"Check {spec.name!r} exceeded max_execution_seconds="
                            f"{self.sql_policy.max_execution_seconds} and was interrupted: {exc}"
                        ),
                        metrics={
                            "exception_type": type(exc).__name__,
                            "max_execution_seconds": self.sql_policy.max_execution_seconds,
                        },
                        duration_ms=elapsed_ms,
                    )
                    results.append(result)
                    if fail_fast:
                        break
                    # Recycle the interrupted connection so subsequent checks start clean.
                    if idx + 1 < total_checks:
                        connection.close()
                        connection, context = self._open_initialized_connection(
                            suite, target_spec, view_name
                        )
                    continue

                results.append(result)
                if fail_fast and result.status is CheckStatus.ERROR:
                    break
        finally:
            connection.close()

        return started_at, datetime.now(UTC), results

    def execute_suite(
        self,
        suite: SuiteSpec,
        dataset_spec: BaseDatasetSpec | None = None,
        *,
        fail_fast: bool = False,
    ) -> Run:
        """Execute a suite, materialize drift events, and atomically persist to the ledger."""
        target_spec: BaseDatasetSpec = (
            dataset_spec if dataset_spec is not None else suite.dataset
        )
        spec_hash = self._calculate_spec_hash(suite)

        # Resolve initial baseline using a short-lived context before check execution.
        init_started_at: datetime = datetime.now(UTC)
        view_name: str = f"view_{target_spec.name}"
        init_con, init_ctx = self._open_initialized_connection(
            suite, target_spec, view_name
        )
        try:
            active_baseline, is_new_baseline = execute_with_timeout(
                init_con,
                lambda _con: self._resolve_baseline(target_spec.name, init_ctx),
                max_execution_seconds=self.sql_policy.max_execution_seconds,
            )
        finally:
            init_con.close()

        for attempt in range(_MAX_BASELINE_CONFLICT_RETRIES):
            started_at, finished_at, results = self._run_checks_once(
                suite,
                target_spec,
                active_baseline,
                fail_fast=fail_fast,
            )
            run_record = Run.from_results(
                suite_name=suite.name,
                dataset_name=target_spec.name,
                spec_sha256=spec_hash,
                started_at=started_at if attempt == 0 else init_started_at,
                finished_at=finished_at,
                results=results,
            )

            if self.audit_ledger is None:
                return run_record

            drift_events = self._extract_drift_events(run_record, active_baseline)
            baseline_to_write = (
                active_baseline.model_copy(update={"source_run_id": run_record.run_id})
                if (is_new_baseline and active_baseline is not None)
                else None
            )

            try:
                self.audit_ledger.record_validation_run(
                    run_record,
                    new_baseline=baseline_to_write,
                    drift_events=drift_events,
                )
                return run_record
            except LedgerBaselineConflictError:
                if attempt + 1 >= _MAX_BASELINE_CONFLICT_RETRIES:
                    raise
                winner = self.audit_ledger.latest_baseline(target_spec.name)
                if winner is None:
                    raise
                active_baseline = winner
                is_new_baseline = False

        raise RuntimeError("Exceeded baseline conflict retries while recording run.")
