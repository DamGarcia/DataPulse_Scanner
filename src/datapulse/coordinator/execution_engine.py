"""DataPulse Execution Engine: Orchestrates the lifecycle of check evaluation, baseline management, and audit ledger recording."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import duckdb

from datapulse.context.runtime_execution_context import (
    QualityGateExecutionContext,
    SqlExecutionEngine,
)
from datapulse.context.sources.databricks_source import (
    DatabricksSqlWarehouseAdapter,
    DatabricksSqlWarehouseConfig,
    get_databricks_session_user,
    pin_delta_snapshot,
)
from datapulse.context.sources.duckdb_source import (
    DatabaseAuditRecord,
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
    _enforce_sql_policy,
    execute_with_timeout,
)
from datapulse.core.baseline_profiler import build_first_run_baseline
from datapulse.core.baseline_store import BaselineStore
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.core.events import AuditLedgerEvent
from datapulse.core.events import AuditLedgerLogField as LogField
from datapulse.core.schema_baseline import (
    BaselineOrigin,
    DriftEvent,
    SchemaBaseline,
)
from datapulse.ledger.audit_ledger import AuditLedgerRepository, BaselineConflictError
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.dataset_loader import DatasetLoaderRegistry
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CheckSpec,
    ClusterDetectionCheckSpec,
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
    DataPatternAnomalyCheckSpec,
    DriftCheckSpec,
    DuckDBDatasetSpec,
    LevenshteinNearMatchCheckSpec,
    PluginCheckSpec,
    SchemaRegressionCheckSpec,
    SuiteSpec,
)

logger = logging.getLogger(__name__)

_MAX_BASELINE_CONFLICT_RETRIES = 3
_WITHIN_TABLE_SCAN_TYPES = (
    ClusterDetectionCheckSpec,
    LevenshteinNearMatchCheckSpec,
    DataPatternAnomalyCheckSpec,
)


class ExecutionEngine:
    """Core orchestration engine dispatching BaseCheck evaluators across their lifecycle."""

    def __init__(
        self,
        registry: CheckRegistry | None = None,
        loader_registry: DatasetLoaderRegistry | None = None,
        schema_baseline: SchemaBaseline | None = None,
        *,
        baseline_store: BaselineStore | None = None,
        audit_ledger: AuditLedgerRepository | None = None,
        baseline_created_by: str = "orchestrator_engine",
        sql_policy: SqlExecutionPolicy | None = None,
        author_trust_level: SqlAuthorTrustLevel = SqlAuthorTrustLevel.UNTRUSTED_USER,
        path_policy: DatabasePathPolicy | None = None,
        provenance_policy: DatabaseProvenancePolicy | None = None,
        source_producer: str | None = None,
        expected_sha256: str | None = None,
        audit_sink: Callable[[DatabaseAuditRecord], None] | None = None,
        baseline_duckdb_spec: DuckDBDatasetSpec | None = None,
        baseline_csv_spec: CsvDatasetSpec | None = None,
        baseline_databricks_spec: DatabricksDatasetSpec | None = None,
        databricks_config: DatabricksSqlWarehouseConfig | None = None,
        databricks_engine_factory: Callable[[], SqlExecutionEngine] | None = None,
        run_actor: str | None = None,
        profile_name: str | None = None,
        profile_sha256: str | None = None,
        environment: str = "DEV",
        catalog: str = "LOCAL",
        baseline_update: bool = False,
    ) -> None:
        self.registry: CheckRegistry = registry or CheckRegistry()
        if loader_registry is None:
            from datapulse.spec.dataset_loader import DatasetLoaderRegistry as LoaderRegistry  # noqa: I001

            loader_registry = LoaderRegistry()
        self.loader_registry: DatasetLoaderRegistry = loader_registry
        self.schema_baseline: SchemaBaseline | None = schema_baseline
        self.baseline_store: BaselineStore | None = baseline_store
        self.audit_ledger: AuditLedgerRepository | None = audit_ledger
        self.baseline_created_by: str = baseline_created_by
        self.sql_policy: SqlExecutionPolicy = sql_policy or SqlExecutionPolicy()
        self.author_trust_level: SqlAuthorTrustLevel = author_trust_level
        self.path_policy: DatabasePathPolicy = path_policy or DatabasePathPolicy()
        self.provenance_policy: DatabaseProvenancePolicy = (
            provenance_policy or DatabaseProvenancePolicy()
        )
        self.source_producer: str | None = source_producer
        self.expected_sha256: str | None = expected_sha256
        self.audit_sink: Callable[[DatabaseAuditRecord], None] | None = audit_sink
        self.baseline_duckdb_spec = baseline_duckdb_spec
        self.baseline_csv_spec = baseline_csv_spec
        self.baseline_databricks_spec = baseline_databricks_spec
        self.databricks_config: DatabricksSqlWarehouseConfig | None = databricks_config
        self.databricks_engine_factory: Callable[[], SqlExecutionEngine] | None = (
            databricks_engine_factory
        )
        env_upper = environment.strip().upper()
        if env_upper not in ("DEV", "TEST", "UAT", "PROD"):
            raise CheckConfigurationError(
                "ExecutionEngine environment must be DEV, TEST, UAT, or PROD."
            )
        catalog_clean = catalog.strip()
        if not catalog_clean:
            raise CheckConfigurationError(
                "ExecutionEngine catalog must be non-empty."
            )
        self.environment = env_upper
        self.catalog = catalog_clean
        self.baseline_update = baseline_update
        self.run_actor = run_actor
        self.profile_name = profile_name
        self.profile_sha256 = profile_sha256

    def _resolve_baseline(
        self,
        dataset_name: str,
        context: QualityGateExecutionContext,
        *,
        source_relation: str | None = None,
    ) -> tuple[SchemaBaseline | None, bool]:
        """Resolve (baseline, is_newly_created) from explicit input, ledger/store, or profiler."""
        if self.schema_baseline is not None:
            return self.schema_baseline, False

        existing: SchemaBaseline | None = None
        if self.audit_ledger is not None:
            baseline_query = {
                "environment": self.environment,
                "catalog": self.catalog,
            }
            if source_relation is not None:
                existing = self.audit_ledger.latest_baseline(
                    dataset_name,
                    **baseline_query,
                    source_relation=source_relation,
                )
            else:
                existing = self.audit_ledger.latest_baseline(
                    dataset_name,
                    **baseline_query,
                )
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

        if existing is not None and not self.baseline_update:
            return existing, False
        created = build_first_run_baseline(
            context,
            environment=self.environment,
            catalog=self.catalog,
            source_relation=source_relation,
            created_by=self.run_actor or self.baseline_created_by,
            version=(
                existing.version + 1
                if existing is not None
                else 1
            ),
            origin=(
                BaselineOrigin.EXPLICIT_UPDATE
                if self.baseline_update
                else BaselineOrigin.AUTO_FIRST_RUN
            ),
        )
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
            """Route runtime dependencies selectively only to check types that accept them."""
            deps: dict[str, Any] = {}
            effective_baseline = (
                active_baseline if active_baseline is not None else self.schema_baseline
            )
            if effective_baseline is not None and isinstance(
                check_spec,
                (
                    SchemaRegressionCheckSpec,
                    DriftCheckSpec,
                ),
            ):
                deps["schema_baseline"] = effective_baseline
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

    def _duckdb_loader_kwargs(self) -> dict[str, Any]:
        """Build policy and provenance kwargs for DuckDBDatasetLoader."""
        return {
            "sql_policy": self.sql_policy,
            "author_trust_level": self.author_trust_level,
            "path_policy": self.path_policy,
            "provenance_policy": self.provenance_policy,
            "source_producer": self.source_producer,
            "expected_sha256": self.expected_sha256,
            "audit_sink": self.audit_sink,
        }


    @staticmethod
    def _close_engine(engine: Any) -> None:
        if hasattr(engine, "close"):
            engine.close()

    def _new_databricks_engine(self) -> SqlExecutionEngine:
        if self.databricks_engine_factory is not None:
            return self.databricks_engine_factory()
        if self.databricks_config is not None:
            return DatabricksSqlWarehouseAdapter.from_sso(self.databricks_config)
        raise CheckConfigurationError(
            "Databricks execution requires a SQL Warehouse config or engine factory."
        )

    def _approved_relation_identifier(self, suite: SuiteSpec) -> str | None:
        if self.baseline_databricks_spec is not None:
            return self.baseline_databricks_spec.name
        if (
            self.baseline_duckdb_spec is not None
            and self.baseline_duckdb_spec.table_name is not None
        ):
            return self.baseline_duckdb_spec.table_name
        if self.baseline_csv_spec is not None:
            return self.baseline_csv_spec.name

        configured_relations: set[str] = set()
        for check in suite.checks:
            if isinstance(check, CrossTableComparisonCheckSpec):
                configured_relations.add(check.baseline_table)
            elif (
                isinstance(check, DataPatternAnomalyCheckSpec)
                and check.uom_comparison_table is not None
            ):
                configured_relations.add(check.uom_comparison_table)
        if len(configured_relations) > 1:
            raise CheckConfigurationError(
                "Within-table scans require one shared approved baseline relation; "
                f"found {sorted(configured_relations)}."
            )
        return next(iter(configured_relations), None)

    @staticmethod
    def _scan_contexts(
        check_spec: CheckSpec,
        context: QualityGateExecutionContext,
    ) -> list[tuple[QualityGateExecutionContext, str, str | None, str | None]]:
        if not isinstance(check_spec, _WITHIN_TABLE_SCAN_TYPES):
            return [(context, check_spec.name, None, None)]
        if context.approved_relation is None:
            raise CheckConfigurationError(
                f"Check '{check_spec.name}' requires a shared approved baseline "
                "relation for within-table scans."
            )

        approved_check_name = f"{check_spec.name}__approved"
        suite_check_names = {check.name for check in context.suite_specification.checks}
        if approved_check_name in suite_check_names:
            raise CheckConfigurationError(
                f"Generated approved-scan name '{approved_check_name}' conflicts "
                "with a configured check name."
            )
        approved_context = replace(
            context,
            virtual_table_identifier=context.approved_relation,
        )
        return [
            (
                approved_context,
                approved_check_name,
                "approved",
                context.approved_relation,
            ),
            (
                context,
                check_spec.name,
                "unapproved_target",
                context.virtual_table_identifier,
            ),
        ]

    @staticmethod
    def _label_scan_result(
        result: CheckResult,
        *,
        check_name: str,
        scan_role: str | None,
        relation: str | None,
    ) -> CheckResult:
        if scan_role is None or relation is None:
            return result
        metrics = dict(result.metrics)
        metrics["scan_relation_role"] = scan_role
        metrics["scan_relation"] = relation
        return result.model_copy(update={"check_name": check_name, "metrics": metrics})

    def _open_initialized_connection(
        self,
        suite: SuiteSpec,
        target_spec: BaseDatasetSpec,
        view_name: str,
    ) -> tuple[Any, QualityGateExecutionContext]:
        """Open either a Databricks SQL Warehouse session or a local in-memory DuckDB connection."""
        approved_relation = self._approved_relation_identifier(suite)
        if (
            any(isinstance(check, _WITHIN_TABLE_SCAN_TYPES) for check in suite.checks)
            and approved_relation is None
        ):
            raise CheckConfigurationError(
                "Cluster, Levenshtein, and pattern checks require the shared approved "
                "baseline relation for within-table scans."
            )

        if isinstance(target_spec, DatabricksDatasetSpec):
            if target_spec.version is None:
                raise CheckConfigurationError(
                    "Databricks target DatasetSpec must pin a source version."
                )
            engine = self._new_databricks_engine()

            try:
                loader = self.loader_registry.get_loader(target_spec)
                loader.register_view(target_spec, engine, view_name)
                if self.baseline_databricks_spec is not None:
                    if self.baseline_databricks_spec.version is None:
                        raise CheckConfigurationError(
                            "Databricks comparison DatasetSpec must pin a source version."
                        )
                    baseline_loader = self.loader_registry.get_loader(
                        self.baseline_databricks_spec
                    )
                    baseline_loader.register_view(
                        self.baseline_databricks_spec,
                        engine,
                        self.baseline_databricks_spec.name,
                    )

                context = QualityGateExecutionContext.initialize_context(
                    connection=engine,
                    view_name=view_name,
                    spec=suite,
                    target_path=(
                        f"{target_spec.catalog}.{target_spec.schema_name}.{target_spec.table_name}"
                    ),
                    dialect="databricks",
                    approved_relation=approved_relation,
                )
                return engine, context
            except Exception:
                self._close_engine(engine)
                raise

        connection = duckdb.connect(database=":memory:")
        try:
            self._enforce_pre_execution_policies(target_spec, connection)
            target_kwargs = (
                self._duckdb_loader_kwargs()
                if isinstance(target_spec, DuckDBDatasetSpec)
                else {}
            )
            loader = self.loader_registry.get_loader(target_spec, **target_kwargs)
            loader.register_view(target_spec, connection, view_name)

            if (
                self.baseline_duckdb_spec is not None
                and self.baseline_duckdb_spec.table_name is not None
            ):
                baseline_loader = self.loader_registry.get_loader(
                    self.baseline_duckdb_spec,
                    **self._duckdb_loader_kwargs(),
                )
                baseline_loader.register_view(
                    self.baseline_duckdb_spec,
                    connection,
                    self.baseline_duckdb_spec.table_name,
                )

            if self.baseline_csv_spec is not None:
                baseline_loader = self.loader_registry.get_loader(
                    self.baseline_csv_spec
                )
                baseline_loader.register_view(
                    self.baseline_csv_spec,
                    connection,
                    self.baseline_csv_spec.name,
                )

            context = QualityGateExecutionContext.initialize_context(
                connection=connection,
                view_name=view_name,
                spec=suite,
                target_path=target_spec.name,
                dialect="duckdb",
                approved_relation=approved_relation,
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
                was_interrupted = False
                should_stop = False
                for scan_context, scan_name, scan_role, relation in self._scan_contexts(
                    spec, context
                ):
                    check_start = time.monotonic()
                    try:
                        if context.dialect == "duckdb":

                            def evaluate_check(
                                _connection: duckdb.DuckDBPyConnection,
                            ) -> CheckResult:
                                return self._evaluate_spec(
                                    spec,
                                    scan_context,
                                    active_baseline=active_baseline,
                                )

                            result = execute_with_timeout(
                                connection,
                                evaluate_check,
                                max_execution_seconds=self.sql_policy.max_execution_seconds,
                            )
                        else:
                            result = self._evaluate_spec(
                                spec,
                                scan_context,
                                active_baseline=active_baseline,
                            )
                    except duckdb.InterruptException as exc:
                        elapsed_ms = int((time.monotonic() - check_start) * 1000)
                        result = CheckResult(
                            check_name=scan_name,
                            check_type=spec.type,
                            severity=spec.severity,
                            status=CheckStatus.ERROR,
                            reason_code=ReasonCode.ENGINE_ERROR,
                            message=(
                                f"Check '{scan_name}' exceeded max_execution_seconds="
                                f"{self.sql_policy.max_execution_seconds} and was interrupted: {exc}"
                            ),
                            metrics={
                                "exception_type": type(exc).__name__,
                                "max_execution_seconds": self.sql_policy.max_execution_seconds,
                            },
                            duration_ms=elapsed_ms,
                        )
                        result = self._label_scan_result(
                            result,
                            check_name=scan_name,
                            scan_role=scan_role,
                            relation=relation,
                        )
                        results.append(result)
                        was_interrupted = True
                        should_stop = fail_fast
                        break

                    result = self._label_scan_result(
                        result,
                        check_name=scan_name,
                        scan_role=scan_role,
                        relation=relation,
                    )
                    results.append(result)
                    if fail_fast and result.status is CheckStatus.ERROR:
                        should_stop = True
                        break

                if should_stop:
                    break
                if was_interrupted and idx + 1 < total_checks:
                    self._close_engine(connection)
                    connection, context = self._open_initialized_connection(
                        suite, target_spec, view_name
                    )
        finally:
            self._close_engine(connection)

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
        if isinstance(target_spec, DatabricksDatasetSpec):
            if not self.profile_name or not self.profile_sha256:
                raise CheckConfigurationError(
                    "Databricks Validation Runs require the approved profile identity."
                )
            pin_engine = self._new_databricks_engine()
            try:
                target_spec = pin_delta_snapshot(target_spec, pin_engine)
                if self.baseline_databricks_spec is not None:
                    self.baseline_databricks_spec = pin_delta_snapshot(
                        self.baseline_databricks_spec,
                        pin_engine,
                    )
                if any(
                    isinstance(check, CrossTableComparisonCheckSpec)
                    for check in suite.checks
                ) and self.baseline_databricks_spec is None:
                    raise CheckConfigurationError(
                        "Databricks cross-table checks require an approved comparison relation."
                    )
                self.run_actor = get_databricks_session_user(pin_engine)
            finally:
                self._close_engine(pin_engine)
            suite = suite.model_copy(update={"dataset": target_spec})

        source_relation: str | None = None
        comparison_relation: str | None = None
        comparison_version: int | None = None
        if isinstance(target_spec, DatabricksDatasetSpec):
            if target_spec.version is None:
                raise CheckConfigurationError(
                    "Databricks target DatasetSpec must pin a source version."
                )
            if not self.profile_sha256:
                raise CheckConfigurationError(
                    "Databricks Validation Runs require the approved profile SHA-256."
                )
            if not self.profile_name:
                raise CheckConfigurationError(
                    "Databricks Validation Runs require a profile name."
                )
            source_relation = (
                f"{target_spec.catalog}.{target_spec.schema_name}.{target_spec.table_name}"
            )
            if self.baseline_databricks_spec is not None:
                if self.baseline_databricks_spec.version is None:
                    raise CheckConfigurationError(
                        "Databricks comparison DatasetSpec must pin a source version."
                    )
                comparison_relation = (
                    f"{self.baseline_databricks_spec.catalog}."
                    f"{self.baseline_databricks_spec.schema_name}."
                    f"{self.baseline_databricks_spec.table_name}"
                )
                comparison_version = self.baseline_databricks_spec.version
        spec_hash = self._calculate_spec_hash(suite)

        init_started_at: datetime = datetime.now(UTC)
        view_name: str = f"view_{target_spec.name}"
        baseline_suite = suite
        baseline_target_spec = target_spec
        if isinstance(target_spec, DatabricksDatasetSpec):
            baseline_target_spec = target_spec.model_copy(
                update={"columns": None, "filters": (), "sample_size": None}
            )
            baseline_suite = suite.model_copy(
                update={"dataset": baseline_target_spec}
            )
        init_con, init_ctx = self._open_initialized_connection(
            baseline_suite, baseline_target_spec, view_name
        )
        try:
            if isinstance(init_con, duckdb.DuckDBPyConnection):
                active_baseline, is_new_baseline = execute_with_timeout(
                    init_con,
                    lambda _con: self._resolve_baseline(target_spec.name, init_ctx),
                    max_execution_seconds=self.sql_policy.max_execution_seconds,
                )
            else:
                active_baseline, is_new_baseline = self._resolve_baseline(
                    target_spec.name,
                    init_ctx,
                    source_relation=source_relation,
                )
        finally:
            self._close_engine(init_con)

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
                environment=self.environment,  # type: ignore[arg-type]
                catalog=self.catalog,
                source_relation=source_relation,
                source_version=(
                    target_spec.version
                    if isinstance(target_spec, DatabricksDatasetSpec)
                    else None
                ),
                comparison_relation=comparison_relation,
                comparison_version=comparison_version,
                run_actor=self.run_actor if source_relation is not None else None,
                profile_name=self.profile_name if source_relation is not None else None,
                profile_sha256=(
                    self.profile_sha256 if source_relation is not None else None
                ),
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
            except BaselineConflictError:
                if attempt + 1 >= _MAX_BASELINE_CONFLICT_RETRIES:
                    raise
                if source_relation is None:
                    winner = self.audit_ledger.latest_baseline(
                        target_spec.name,
                        environment=self.environment,
                        catalog=self.catalog,
                    )
                else:
                    winner = self.audit_ledger.latest_baseline(
                        target_spec.name,
                        environment=self.environment,
                        catalog=self.catalog,
                        source_relation=source_relation,
                    )
                if winner is None:
                    raise
                active_baseline = winner
                is_new_baseline = False

        raise RuntimeError("Exceeded baseline conflict retries while recording run.")
