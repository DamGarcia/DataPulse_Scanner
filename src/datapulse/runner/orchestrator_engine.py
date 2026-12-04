"""DataPulse Execution Engine: Orchestrates BaseCheck lifecycles across DuckDB."""

from __future__ import annotations

import hashlib
import json
import logging
import os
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
    from datapulse.core.schema_baseline import SchemaBaseline

logger = logging.getLogger(__name__)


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
    ) -> SchemaBaseline | None:
        """Resolve an active baseline from explicit input, BaselineStore, or first-run profiling."""
        if self.schema_baseline is not None:
            return self.schema_baseline
        if self.baseline_store is None:
            return None

        existing = self.baseline_store.get_latest(dataset_name)
        logger.debug(
            "Baseline lookup completed.",
            extra={
                "event": AuditLedgerEvent.BASELINE_LOADED,
                LogField.DATASET: dataset_name,
                LogField.FOUND: existing is not None,
                LogField.BASELINE_VERSION: existing.version
                if existing is not None
                else None,
            },
        )
        if existing is not None:
            return existing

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
        return created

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

    def execute_suite(
        self,
        suite: SuiteSpec,
        dataset_spec: BaseDatasetSpec | None = None,
        *,
        fail_fast: bool = False,
    ) -> Run:
        """Resolve a dataset loader, register the target view, run checks, and return a Run."""
        target_spec: BaseDatasetSpec = (
            dataset_spec if dataset_spec is not None else suite.dataset
        )
        started_at: datetime = datetime.now(UTC)
        connection: duckdb.DuckDBPyConnection = duckdb.connect(database=":memory:")
        view_name: str = f"view_{target_spec.name}"
        results: list[CheckResult] = []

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
            active_baseline = self._resolve_baseline(target_spec.name, context)
            for spec in suite.checks:
                result = self._evaluate_spec(
                    spec, context, active_baseline=active_baseline
                )
                results.append(result)
                if fail_fast and result.status is CheckStatus.ERROR:
                    break
        finally:
            connection.close()

        return Run.from_results(
            suite_name=suite.name,
            dataset_name=target_spec.name,
            spec_sha256=self._calculate_spec_hash(suite),
            started_at=started_at,
            finished_at=datetime.now(UTC),
            results=results,
        )
