"""Orchestrate check evaluation, baseline management, and audit ledger recording."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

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
    DEFAULT_MAX_EXECUTION_SECONDS,
    execute_with_timeout,
    validate_max_execution_seconds,
)
from datapulse.core.baseline_profiler import build_first_run_baseline
from datapulse.core.baseline_store import BaselineStore
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.check_result import CheckResult, Run, ScanScope
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.core.events import AuditLedgerEvent
from datapulse.core.events import AuditLedgerLogField as LogField
from datapulse.core.schema_baseline import (
    BaselineOrigin,
    DriftEvent,
    SchemaBaseline,
)
from datapulse.ledger.audit_ledger import AuditLedgerRepository, BaselineConflictError
from datapulse.plugins.check_registry import CheckRegistry, CheckResolutionIssue
from datapulse.spec.dataset_loader import DatasetLoaderRegistry
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CheckSpec,
    ClusterDetectionCheckSpec,
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
    DataPatternAnomalyCheckSpec,
    DomainRuleScanCheckSpec,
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
    DomainRuleScanCheckSpec,
)


class CheckExecutionEngine:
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
        max_execution_seconds: float = DEFAULT_MAX_EXECUTION_SECONDS,
        baseline_duckdb_spec: DuckDBDatasetSpec | None = None,
        baseline_csv_spec: CsvDatasetSpec | None = None,
        baseline_databricks_spec: DatabricksDatasetSpec | None = None,
        databricks_config: DatabricksSqlWarehouseConfig | None = None,
        databricks_engine_factory: Callable[[], SqlExecutionEngine] | None = None,
        run_actor: str | None = None,
        profile_name: str | None = None,
        profile_sha256: str | None = None,
        scan_approved_relation: bool = True,
        scan_scope: ScanScope | None = None,
        environment: str = "DEV",
        catalog: str = "LOCAL",
        baseline_update: bool = False,
    ) -> None:
        self.registry: CheckRegistry = registry or CheckRegistry()
        if loader_registry is None:
            loader_registry = DatasetLoaderRegistry()
        self.loader_registry: DatasetLoaderRegistry = loader_registry
        self.schema_baseline: SchemaBaseline | None = schema_baseline
        self.baseline_store: BaselineStore | None = baseline_store
        self.audit_ledger: AuditLedgerRepository | None = audit_ledger
        self.baseline_created_by: str = baseline_created_by
        self.max_execution_seconds = validate_max_execution_seconds(
            max_execution_seconds
        )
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
                "CheckExecutionEngine environment must be DEV, TEST, UAT, or PROD."
            )
        catalog_clean = catalog.strip()
        if not catalog_clean:
            raise CheckConfigurationError(
                "CheckExecutionEngine catalog must be non-empty."
            )
        self.environment = env_upper
        self.catalog = catalog_clean
        self.baseline_update = baseline_update
        self.run_actor = run_actor
        self.profile_name = profile_name
        self.profile_sha256 = profile_sha256
        self.scan_approved_relation = scan_approved_relation
        self.scan_scope = scan_scope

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
            version=(existing.version + 1 if existing is not None else 1),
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
        for check, serialized in zip(suite.checks, spec_dict["checks"], strict=True):
            if serialized.get("exclude_columns") == []:
                serialized.pop("exclude_columns")
            if serialized.get("compare_all_columns") is False:
                serialized.pop("compare_all_columns")
            if isinstance(check, PluginCheckSpec) and serialized["columns"] is None:
                serialized.pop("columns")
        encoded_spec: bytes = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded_spec).hexdigest()

    @staticmethod
    def _resolution_issue_results(
        suite: SuiteSpec,
        issues: tuple[CheckResolutionIssue, ...],
    ) -> list[CheckResult]:
        """Convert check-type resolution issues into Validation Run errors."""
        specs_by_name = {spec.name: spec for spec in suite.checks}
        return [
            CheckResult(
                check_name=issue.check_name,
                check_type=issue.check_type,
                severity=specs_by_name[issue.check_name].severity,
                status=CheckStatus.ERROR,
                reason_code=issue.reason_code,
                message=issue.message,
                duration_ms=0,
            )
            for issue in issues
        ]

    def _record_setup_error_run(
        self,
        suite: SuiteSpec,
        target_spec: BaseDatasetSpec,
        results: list[CheckResult],
        *,
        started_at: datetime,
    ) -> Run:
        """Persist setup errors without attaching a newly created baseline candidate."""
        source_relation: str | None = None
        source_version: int | None = None
        comparison_relation: str | None = None
        comparison_version: int | None = None
        if isinstance(target_spec, DatabricksDatasetSpec):
            source_relation = f"{target_spec.catalog}.{target_spec.schema_name}.{target_spec.table_name}"
            source_version = target_spec.version
            if self.baseline_databricks_spec is not None:
                comparison_relation = (
                    f"{self.baseline_databricks_spec.catalog}."
                    f"{self.baseline_databricks_spec.schema_name}."
                    f"{self.baseline_databricks_spec.table_name}"
                )
                comparison_version = self.baseline_databricks_spec.version

        run = Run.from_results(
            suite_name=suite.name,
            dataset_name=target_spec.name,
            environment=self.environment,  # type: ignore[arg-type]
            catalog=self.catalog,
            source_relation=source_relation,
            source_version=source_version,
            comparison_relation=comparison_relation,
            comparison_version=comparison_version,
            run_actor=self.run_actor if source_relation is not None else None,
            profile_name=self.profile_name if source_relation is not None else None,
            profile_sha256=(
                self.profile_sha256 if source_relation is not None else None
            ),
            scan_scope=self.scan_scope,
            spec_sha256=self._calculate_spec_hash(suite),
            started_at=started_at,
            finished_at=datetime.now(UTC),
            results=results,
        )
        if self.audit_ledger is not None:
            self.audit_ledger.record_validation_run(run, new_baseline=None)
        return run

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
                isinstance(check, DomainRuleScanCheckSpec)
                and check.uom_comparison_table is not None
            ):
                configured_relations.add(check.uom_comparison_table)
        if len(configured_relations) > 1:
            raise CheckConfigurationError(
                "Within-table scans require one shared approved baseline relation; "
                f"found {sorted(configured_relations)}."
            )
        return next(iter(configured_relations), None)

    def _scan_contexts(
        self,
        check_spec: CheckSpec,
        context: QualityGateExecutionContext,
    ) -> list[tuple[QualityGateExecutionContext, str, str | None, str | None]]:
        if not isinstance(check_spec, _WITHIN_TABLE_SCAN_TYPES):
            return [(context, check_spec.name, None, None)]
        if not self.scan_approved_relation:
            return [
                (
                    context,
                    check_spec.name,
                    "unapproved_target",
                    context.virtual_table_identifier,
                )
            ]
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

        import duckdb

        connection = duckdb.connect(database=":memory:")
        try:
            loader = self.loader_registry.get_loader(target_spec)
            loader.register_view(target_spec, connection, view_name)

            if (
                isinstance(target_spec, DuckDBDatasetSpec)
                and target_spec.database is not None
                and approved_relation is not None
            ):
                parts = approved_relation.split(".")
                database_path = target_spec.database.expanduser().resolve()
                if (
                    len(parts) == 3
                    and parts[0].casefold() == database_path.stem.casefold()
                ):
                    attached = connection.execute(
                        "SELECT database_name FROM duckdb_databases() WHERE path = ?",
                        [str(database_path)],
                    ).fetchone()
                    if attached is None:
                        raise CheckConfigurationError(
                            f"Configured DuckDB baseline catalog '{parts[0]}' "
                            "is not attached to the execution connection."
                        )
                    approved_relation = ".".join((attached[0], parts[1], parts[2]))

            if (
                self.baseline_duckdb_spec is not None
                and self.baseline_duckdb_spec.table_name is not None
            ):
                baseline_loader = self.loader_registry.get_loader(
                    self.baseline_duckdb_spec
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
        *,
        check_cls: type[BaseCheck] | None = None,
    ) -> CheckResult:
        """Resolve, instantiate via `from_spec`, and execute one check lifecycle."""
        if check_cls is None:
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

        evaluator_or_error = self._instantiate_spec(
            check_spec,
            check_cls,
            active_baseline,
            check_name=check_spec.name,
        )
        if isinstance(evaluator_or_error, CheckResult):
            return evaluator_or_error
        return BaseCheck.evaluate(evaluator_or_error, context)

    def _instantiate_spec(
        self,
        check_spec: CheckSpec,
        check_cls: type[BaseCheck],
        active_baseline: SchemaBaseline | None,
        *,
        check_name: str,
    ) -> BaseCheck | CheckResult:
        """Build one evaluator and convert construction failures to error results."""
        try:
            if not isinstance(check_cls, type) or not issubclass(check_cls, BaseCheck):
                raise TypeError(
                    f"Registered handler for {check_spec.type!r} must be a BaseCheck subclass, "
                    f"got {check_cls!r}."
                )

            BaseCheck.validate_lifecycle(check_cls)
            check = check_cls.from_spec(
                check_spec,
                **self._build_runtime_deps(check_spec, active_baseline=active_baseline),
            )
            if not isinstance(check, check_cls):
                raise TypeError(
                    f"{check_cls.__name__}.from_spec() must return an instance of "
                    f"{check_cls.__name__}, got {type(check).__name__}."
                )
            BaseCheck.validate_lifecycle(type(check))
            if getattr(check.evaluate, "__func__", None) is not BaseCheck.evaluate:
                raise TypeError(
                    f"{type(check).__name__} must not replace BaseCheck.evaluate on an instance."
                )
            if isinstance(check_spec, PluginCheckSpec):
                BaseCheck._bind_plugin_column_selection(check, check_spec)
            return check
        except Exception as exc:
            if isinstance(exc, CheckConfigurationError):
                reason = ReasonCode.CONFIGURATION_INVALID
            elif isinstance(check_spec, PluginCheckSpec):
                reason = ReasonCode.PLUGIN_LOAD_FAILED
            else:
                reason = ReasonCode.ENGINE_ERROR

            return CheckResult(
                check_name=check_name,
                check_type=check_spec.type,
                severity=check_spec.severity,
                status=CheckStatus.ERROR,
                reason_code=reason,
                message=sanitize_text(
                    f"Failed to instantiate check {check_name!r}: {exc}"
                ),
                metrics={"exception_type": type(exc).__name__},
                duration_ms=0,
            )

    def _run_checks_once(
        self,
        suite: SuiteSpec,
        target_spec: BaseDatasetSpec,
        active_baseline: SchemaBaseline | None,
        *,
        fail_fast: bool,
        resolved_check_classes: tuple[type[BaseCheck], ...] | None = None,
    ) -> tuple[datetime, datetime, list[CheckResult], bool]:
        """Construct all evaluators, then evaluate them; return whether setup failed."""
        started_at: datetime = datetime.now(UTC)
        check_classes = resolved_check_classes or tuple(
            self.registry.resolve(spec.type) for spec in suite.checks
        )
        view_name: str = f"view_{target_spec.name}"
        results: list[CheckResult] = []
        connection, context = self._open_initialized_connection(
            suite, target_spec, view_name
        )

        try:
            evaluators_by_check: list[list[BaseCheck]] = []
            construction_errors: list[CheckResult] = []
            for idx, spec in enumerate(suite.checks):
                evaluators: list[BaseCheck] = []
                for _, scan_name, scan_role, relation in self._scan_contexts(
                    spec, context
                ):
                    evaluator_or_error = self._instantiate_spec(
                        spec,
                        check_classes[idx],
                        active_baseline,
                        check_name=scan_name,
                    )
                    if isinstance(evaluator_or_error, CheckResult):
                        construction_errors.append(
                            self._label_scan_result(
                                evaluator_or_error,
                                check_name=scan_name,
                                scan_role=scan_role,
                                relation=relation,
                            )
                        )
                    else:
                        evaluators.append(evaluator_or_error)
                evaluators_by_check.append(evaluators)

            if construction_errors:
                return started_at, datetime.now(UTC), construction_errors, True

            interrupt_exceptions: tuple[type[Exception], ...] = ()
            if context.dialect == "duckdb":
                import duckdb

                interrupt_exceptions = (duckdb.InterruptException,)
            total_checks = len(suite.checks)
            empty_scanner_target = False
            for idx, spec in enumerate(suite.checks):
                was_interrupted = False
                should_stop = False
                scan_contexts = self._scan_contexts(spec, context)
                for scan_idx, (
                    scan_context,
                    scan_name,
                    scan_role,
                    relation,
                ) in enumerate(scan_contexts):
                    evaluator = evaluators_by_check[idx][scan_idx]
                    can_check_schema = spec.type == "schema_regression" and (
                        active_baseline is not None or self.schema_baseline is not None
                    )
                    if (
                        empty_scanner_target
                        and spec.type != "cross_table_comparison"
                        and not can_check_schema
                    ):
                        results.append(
                            CheckResult(
                                check_name=scan_name,
                                check_type=spec.type,
                                severity=spec.severity,
                                status=CheckStatus.SKIPPED,
                                reason_code=ReasonCode.EMPTY_TARGET,
                                message="Not assessed because the target scope contains no rows.",
                                duration_ms=0,
                            )
                        )
                        continue
                    check_start = time.monotonic()
                    try:
                        if context.dialect == "duckdb":

                            def evaluate_check(
                                _connection: duckdb.DuckDBPyConnection,
                            ) -> CheckResult:
                                return BaseCheck.evaluate(evaluator, scan_context)

                            result = execute_with_timeout(
                                connection,
                                evaluate_check,
                                max_execution_seconds=self.max_execution_seconds,
                            )
                        else:
                            result = BaseCheck.evaluate(evaluator, scan_context)
                    except interrupt_exceptions as exc:
                        elapsed_ms = int((time.monotonic() - check_start) * 1000)
                        result = CheckResult(
                            check_name=scan_name,
                            check_type=spec.type,
                            severity=spec.severity,
                            status=CheckStatus.ERROR,
                            reason_code=ReasonCode.ENGINE_ERROR,
                            message=(
                                f"Check '{scan_name}' exceeded max_execution_seconds="
                                f"{self.max_execution_seconds} and was interrupted: {exc}"
                            ),
                            metrics={
                                "exception_type": type(exc).__name__,
                                "max_execution_seconds": self.max_execution_seconds,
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
                    if (
                        self.scan_scope is not None
                        and spec.type == "row_count"
                        and result.metrics.get("row_count") == 0
                    ):
                        empty_scanner_target = True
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

        return started_at, datetime.now(UTC), results, False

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
        resolution_issues = self.registry.validate_specs(suite.checks)
        if resolution_issues:
            return self._record_setup_error_run(
                suite,
                target_spec,
                self._resolution_issue_results(suite, resolution_issues),
                started_at=datetime.now(UTC),
            )
        resolved_check_classes = tuple(
            self.registry.resolve(spec.type) for spec in suite.checks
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
                if (
                    any(
                        isinstance(check, CrossTableComparisonCheckSpec)
                        for check in suite.checks
                    )
                    and self.baseline_databricks_spec is None
                ):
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
            source_relation = f"{target_spec.catalog}.{target_spec.schema_name}.{target_spec.table_name}"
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
        scanner_target_empty = False
        if self.scan_scope is not None:
            scope_con, scope_ctx = self._open_initialized_connection(
                suite, target_spec, view_name
            )
            try:
                scanner_target_empty = (
                    scope_ctx.engine.execute(
                        f"SELECT 1 FROM {scope_ctx.format_relation()} LIMIT 1"
                    ).fetchone()
                    is None
                )
            finally:
                self._close_engine(scope_con)
        baseline_suite = suite
        baseline_target_spec = target_spec
        if isinstance(target_spec, DatabricksDatasetSpec):
            baseline_target_spec = target_spec.model_copy(
                update={"columns": None, "filters": (), "sample_size": None}
            )
            baseline_suite = suite.model_copy(update={"dataset": baseline_target_spec})
        init_con, init_ctx = self._open_initialized_connection(
            baseline_suite, baseline_target_spec, view_name
        )
        try:
            is_local_connection = False
            if init_ctx.dialect == "duckdb":
                import duckdb

                is_local_connection = isinstance(init_con, duckdb.DuckDBPyConnection)
            if scanner_target_empty:
                active_baseline = self.schema_baseline
                if active_baseline is None and self.audit_ledger is not None:
                    baseline_query = {
                        "environment": self.environment,
                        "catalog": self.catalog,
                    }
                    if source_relation is not None:
                        baseline_query["source_relation"] = source_relation
                    active_baseline = self.audit_ledger.latest_baseline(
                        target_spec.name, **baseline_query
                    )
                elif active_baseline is None and self.baseline_store is not None:
                    active_baseline = self.baseline_store.get_latest(target_spec.name)
                is_new_baseline = False
            elif is_local_connection:
                active_baseline, is_new_baseline = execute_with_timeout(
                    init_con,
                    lambda _con: self._resolve_baseline(target_spec.name, init_ctx),
                    max_execution_seconds=self.max_execution_seconds,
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
            started_at, finished_at, results, setup_failed = self._run_checks_once(
                suite,
                target_spec,
                active_baseline,
                fail_fast=fail_fast,
                resolved_check_classes=resolved_check_classes,
            )
            if setup_failed:
                return self._record_setup_error_run(
                    suite,
                    target_spec,
                    results,
                    started_at=init_started_at,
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
                scan_scope=self.scan_scope,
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
