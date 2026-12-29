from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from datapulse.coordinator import check_execution_engine as ee_mod
from datapulse.coordinator.check_execution_engine import (
    _MAX_BASELINE_CONFLICT_RETRIES,
    CheckExecutionEngine,
)
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.check_result import CheckResult, Run, ScanScope
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.core.schema_baseline import (
    BaselineOrigin,
    ColumnSchema,
    DriftEvent,
    SchemaBaseline,
)
from datapulse.ledger.audit_ledger import (
    BaselineConflictError,
)
from datapulse.plugins.check_registry import CheckResolutionIssue
from datapulse.spec.specifications import (
    ClusterDetectionCheckSpec,
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    CsvFilter,
    DatabricksDatasetSpec,
    DatabricksFilter,
    DataPatternAnomalyCheckSpec,
    DomainRuleScanCheckSpec,
    DuckDBDatasetSpec,
    LevenshteinNearMatchCheckSpec,
    NotNullCheckSpec,
    PluginCheckSpec,
    RowCountCheckSpec,
    SchemaRegressionCheckSpec,
    SuiteSpec,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


def _make_baseline(
    *,
    dataset_name: str = "orders_ds",
    version: int = 1,
    origin: BaselineOrigin = BaselineOrigin.AUTO_FIRST_RUN,
    created_by: str = "profiler",
    source_relation: str | None = None,
    source_run_id: Any = None,
) -> SchemaBaseline:
    return SchemaBaseline(
        dataset_name=dataset_name,
        environment="DEV",
        catalog="LOCAL",
        source_relation=source_relation,
        version=version,
        origin=origin,
        columns=(ColumnSchema(name="id", dtype="BIGINT", stats={}),),
        created_at=datetime(2026, 12, 5, 10, 0, 0, tzinfo=UTC),
        created_by=created_by,
        source_run_id=source_run_id,
    )


def _make_check_cls(recorded: dict[str, Any]) -> type[BaseCheck]:
    class _Check(BaseCheck):
        @classmethod
        def from_spec(cls, spec: Any, **kwargs: Any):
            recorded["spec"] = spec
            recorded["kwargs"] = kwargs
            return cls(name="chk_ok", severity=Severity.CRITICAL)

        def pre_check(self, context: Any) -> None:
            del context

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            del context
            recorded["evaluated"] = True
            return CheckStatus.PASSED, None, "ok", {}

    return _Check


class _DictRegistry:
    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers

    def resolve(self, check_type: str) -> Any:
        if check_type not in self._handlers:
            raise KeyError(check_type)
        return self._handlers[check_type]

    def validate_specs(
        self, specs: tuple[Any, ...]
    ) -> tuple[CheckResolutionIssue, ...]:
        return tuple(
            CheckResolutionIssue(
                check_name=spec.name,
                check_type=spec.type,
                reason_code=ReasonCode.UNKNOWN_CHECK_TYPE,
                message=f"No check evaluator registered for type {spec.type!r}.",
            )
            for spec in specs
            if spec.type not in self._handlers
        )


def _make_suite(
    *,
    suite_name: str = "orders_suite",
    dataset_name: str = "orders_ds",
    table_name: str | None = "raw_orders",
    sql_query: str | None = None,
    checks: tuple[Any, ...] | None = None,
) -> SuiteSpec:
    ds = DuckDBDatasetSpec(
        name=dataset_name,
        table_name=table_name,
        sql_query=sql_query,
    )
    return SuiteSpec(
        name=suite_name,
        dataset=ds,
        checks=checks
        or (
            NotNullCheckSpec(
                name="chk_not_null",
                type="not_null",
                columns=("id",),
                severity=Severity.CRITICAL,
            ),
        ),
    )


def _patch_unit_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ee_mod.QualityGateExecutionContext,
        "initialize_context",
        staticmethod(MagicMock),
    )
    monkeypatch.setattr(
        ee_mod,
        "execute_with_timeout",
        lambda con, op, *, max_execution_seconds: op(con),
    )


class TestEngineInitAndDeps:
    def test_defaults_normalization(self) -> None:
        engine = CheckExecutionEngine()

        assert engine.schema_baseline is None
        assert engine.baseline_store is None
        assert engine.audit_ledger is None
        assert engine.baseline_created_by == "orchestrator_engine"

    def test_build_runtime_deps_excludes_checks_without_schema_requirements(
        self,
    ) -> None:
        engine_base = _make_baseline(version=1)
        active_base = _make_baseline(version=3)
        engine = CheckExecutionEngine(schema_baseline=engine_base)
        cmp_spec = CrossTableComparisonCheckSpec(
            name="cmp1",
            type="cross_table_comparison",
            baseline_table="ref_tbl",
            dedup_key_fields=("mkv_number",),
            metadata_fields=("supply_chain_stage",),
            compare_columns=("val",),
        )
        nn_spec = NotNullCheckSpec(name="nn1", type="not_null", columns=("val",))

        assert engine._build_runtime_deps(cmp_spec, active_baseline=active_base) == {}
        assert engine._build_runtime_deps(nn_spec, active_baseline=active_base) == {}


class TestDatabricksSnapshotExecution:
    def test_pins_both_relations_and_profiles_full_target_scope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = DatabricksDatasetSpec(
            name="target_ds",
            catalog="main",
            schema="quality",
            table_name="target",
            columns=("request_id",),
            filters=(
                DatabricksFilter(
                    column="mkv_number",
                    operator="=",
                    value="mkv-1",
                ),
            ),
            sample_size=10,
        )
        comparison = DatabricksDatasetSpec(
            name="comparison_ds",
            catalog="main",
            schema="quality",
            table_name="comparison",
        )
        comparison_check = CrossTableComparisonCheckSpec(
            name="compare",
            type="cross_table_comparison",
            baseline_table="comparison_table",
            dedup_key_fields=("request_id",),
            metadata_fields=("source_system",),
        )
        suite = SuiteSpec(
            name="databricks_suite",
            dataset=target,
            checks=(comparison_check,),
        )
        pinned_relations: list[str] = []

        def pin_snapshot(
            spec: DatabricksDatasetSpec, _engine: Any
        ) -> DatabricksDatasetSpec:
            relation = f"{spec.catalog}.{spec.schema_name}.{spec.table_name}"
            pinned_relations.append(relation)
            version = 17 if spec is target else 29
            return spec.model_copy(update={"version": version})

        baseline = _make_baseline(
            dataset_name="target_ds",
            source_relation="main.quality.target",
        )
        ledger = MagicMock()
        ledger.latest_baseline.return_value = None
        engine = CheckExecutionEngine(
            audit_ledger=ledger,
            environment="DEV",
            catalog="main",
            databricks_engine_factory=MagicMock(return_value=object()),
            baseline_databricks_spec=comparison,
            profile_name="approved-profile",
            profile_sha256="a" * 64,
        )
        context = MagicMock(dialect="databricks")
        open_connection = MagicMock(return_value=(object(), context))
        monkeypatch.setattr(engine, "_open_initialized_connection", open_connection)
        monkeypatch.setattr(engine, "_close_engine", lambda _connection: None)
        monkeypatch.setattr(ee_mod, "pin_delta_snapshot", pin_snapshot)
        monkeypatch.setattr(
            ee_mod, "get_databricks_session_user", lambda _engine: "actor@example.com"
        )
        monkeypatch.setattr(
            ee_mod, "build_first_run_baseline", MagicMock(return_value=baseline)
        )
        now = datetime.now(UTC)
        result = CheckResult(
            check_name="compare",
            check_type="cross_table_comparison",
            severity=Severity.CRITICAL,
            status=CheckStatus.PASSED,
            reason_code=None,
            message="Comparison passed.",
            metrics={},
            duration_ms=1,
        )
        monkeypatch.setattr(
            engine,
            "_run_checks_once",
            MagicMock(return_value=(now, now, [result], False)),
        )

        run = engine.execute_suite(suite)

        assert pinned_relations == ["main.quality.target", "main.quality.comparison"]
        assert run.source_version == 17
        assert run.comparison_version == 29
        assert run.source_relation == "main.quality.target"
        assert run.comparison_relation == "main.quality.comparison"
        assert run.run_actor == "actor@example.com"
        baseline_target_spec = open_connection.call_args.args[1]
        assert baseline_target_spec.filters == ()
        assert baseline_target_spec.columns is None
        assert baseline_target_spec.sample_size is None
        ledger.record_validation_run.assert_called_once()


class TestBaselineSpecHashAndDrift:
    def test_resolve_baseline_precedence_and_first_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        explicit = _make_baseline(version=10)
        ledger = MagicMock()
        store = MagicMock()
        engine = CheckExecutionEngine(
            schema_baseline=explicit, baseline_store=store, audit_ledger=ledger
        )

        assert engine._resolve_baseline("orders_ds", MagicMock()) == (explicit, False)
        ledger.latest_baseline.assert_not_called()
        store.get_latest.assert_not_called()

        ledger_only = CheckExecutionEngine(audit_ledger=ledger)
        ledger.latest_baseline.return_value = None
        created = _make_baseline(version=1, created_by="actor_x")
        monkeypatch.setattr(
            ee_mod, "build_first_run_baseline", MagicMock(return_value=created)
        )

        resolved, is_new = ledger_only._resolve_baseline("orders_ds", MagicMock())
        assert resolved == created
        assert is_new is True

    def test_calculate_spec_hash_is_deterministic(self) -> None:
        s1 = _make_suite(table_name="t_a")
        s2 = _make_suite(table_name="t_a")
        s3 = _make_suite(table_name="t_b")

        assert CheckExecutionEngine._calculate_spec_hash(
            s1
        ) == CheckExecutionEngine._calculate_spec_hash(s2)
        assert CheckExecutionEngine._calculate_spec_hash(
            s1
        ) != CheckExecutionEngine._calculate_spec_hash(s3)

    def test_extract_drift_events_filters_invalid_and_non_failed(self) -> None:
        now = datetime.now(UTC)
        run_id = uuid4()
        baseline = _make_baseline(version=4)
        failed = CheckResult(
            check_name="drift_chk",
            check_type="drift",
            severity=Severity.CRITICAL,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DRIFT_DETECTED,
            message="drift",
            metrics={
                "drift_events": [
                    {
                        "column_name": "col1",
                        "metric": "psi",
                        "observed": 0.5,
                        "threshold": 0.2,
                    },
                    {
                        "column_name": "col2",
                        "metric": "psi",
                        "observed": True,
                        "threshold": 0.2,
                    },
                    {
                        "column_name": "col3",
                        "metric": "psi",
                        "observed": 0.3,
                        "threshold": 0.2,
                        "baseline_version": 2,
                    },
                ]
            },
            duration_ms=3,
        )
        passed = CheckResult(
            check_name="pass_chk",
            check_type="drift",
            severity=Severity.CRITICAL,
            status=CheckStatus.PASSED,
            reason_code=None,
            message="ok",
            metrics={
                "drift_events": [
                    {
                        "column_name": "col4",
                        "metric": "psi",
                        "observed": 0.9,
                        "threshold": 0.2,
                    }
                ]
            },
            duration_ms=1,
        )
        run = Run(
            run_id=run_id,
            suite_name="s",
            dataset_name="orders_ds",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256="a" * 64,
            started_at=now,
            finished_at=now,
            overall_status=CheckStatus.FAILED,
            exit_code=ExitCode.CHECKS_FAILED,
            results=(failed, passed),
        )

        assert CheckExecutionEngine._extract_drift_events(run, None) == []
        events = CheckExecutionEngine._extract_drift_events(run, baseline)
        assert len(events) == 2
        assert isinstance(events[0], DriftEvent)
        assert events[0].baseline_version == 4
        assert events[1].baseline_version == 2


class TestPoliciesAndEvaluateSpec:
    def test_evaluate_spec_handles_unknown_invalid_class_and_plugin_error(self) -> None:
        class _BadPlugin(BaseCheck):
            @classmethod
            def from_spec(cls, spec: Any, **kwargs: Any):
                raise RuntimeError("boom")

            def pre_check(self, context: Any) -> None:
                raise AssertionError("unreachable")

            def run_check(
                self, context: Any
            ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                raise AssertionError("unreachable")

        engine = CheckExecutionEngine(
            registry=cast(
                Any, _DictRegistry({"not_null": object, "bad_plug": _BadPlugin})
            )
        )

        r_unknown = engine._evaluate_spec(
            PluginCheckSpec(name="p1", type="unknown_type"), MagicMock()
        )
        assert r_unknown.status is CheckStatus.ERROR
        assert r_unknown.reason_code == ReasonCode.UNKNOWN_CHECK_TYPE

        r_invalid_cls = engine._evaluate_spec(
            NotNullCheckSpec(name="n1", type="not_null", columns=("id",)), MagicMock()
        )
        assert r_invalid_cls.status is CheckStatus.ERROR
        assert r_invalid_cls.reason_code == ReasonCode.ENGINE_ERROR

        r_plug_err = engine._evaluate_spec(
            PluginCheckSpec(name="p2", type="bad_plug"), MagicMock()
        )
        assert r_plug_err.status is CheckStatus.ERROR
        assert r_plug_err.reason_code == ReasonCode.PLUGIN_LOAD_FAILED


class TestExecuteSuiteAndLedger:
    def test_unresolved_type_persists_error_run_before_dataset_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "datapulse.core.registry.importlib.metadata.entry_points",
            lambda: SimpleNamespace(select=lambda *, group: ()),
        )
        ledger = MagicMock()
        engine = CheckExecutionEngine(audit_ledger=ledger)

        def unexpected_dataset_setup(*args: Any, **kwargs: Any) -> None:
            pytest.fail("unresolved check types must fail before dataset setup")

        monkeypatch.setattr(
            engine, "_open_initialized_connection", unexpected_dataset_setup
        )
        suite = _make_suite(
            checks=(PluginCheckSpec(name="missing_check", type="missing_plugin"),)
        )

        run = engine.execute_suite(suite)

        assert run.exit_code is ExitCode.RUN_ERROR
        assert len(run.results) == 1
        assert run.results[0].reason_code is ReasonCode.UNKNOWN_CHECK_TYPE
        assert run.results[0].check_name == "missing_check"
        ledger.latest_baseline.assert_not_called()
        ledger.record_validation_run.assert_called_once()
        persisted_args, persisted_kwargs = ledger.record_validation_run.call_args
        assert persisted_args[0] is run
        assert persisted_kwargs["new_baseline"] is None

    def test_all_evaluators_construct_before_any_evaluation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        class FirstPlugin(BaseCheck):
            @classmethod
            def from_spec(cls, spec: Any, **kwargs: Any) -> FirstPlugin:
                del kwargs
                events.append("construct_first")
                return cls(name=spec.name, severity=spec.severity)

            def pre_check(self, context: Any) -> None:
                del context
                events.append("evaluate_first")

            def run_check(
                self, context: Any
            ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                del context
                return CheckStatus.PASSED, None, "ok", {}

        class InvalidPlugin(BaseCheck):
            @classmethod
            def from_spec(cls, spec: Any, **kwargs: Any) -> InvalidPlugin:
                del spec, kwargs
                events.append("construct_invalid")
                raise CheckConfigurationError("invalid plugin parameters")

            def pre_check(self, context: Any) -> None:
                del context

            def run_check(
                self, context: Any
            ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                del context
                return CheckStatus.PASSED, None, "unreachable", {}

        class UnavailablePlugin(BaseCheck):
            @classmethod
            def from_spec(cls, spec: Any, **kwargs: Any) -> UnavailablePlugin:
                del spec, kwargs
                events.append("construct_unavailable")
                raise ImportError("plugin dependency unavailable")

            def pre_check(self, context: Any) -> None:
                del context

            def run_check(
                self, context: Any
            ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                del context
                return CheckStatus.PASSED, None, "unreachable", {}

        entry_points = (
            SimpleNamespace(name="first_plugin", load=lambda: FirstPlugin),
            SimpleNamespace(name="invalid_plugin", load=lambda: InvalidPlugin),
            SimpleNamespace(name="unavailable_plugin", load=lambda: UnavailablePlugin),
        )
        monkeypatch.setattr(
            "datapulse.core.registry.importlib.metadata.entry_points",
            lambda: SimpleNamespace(
                select=lambda *, group: (
                    entry_points if group == "datapulse.checks" else ()
                )
            ),
        )
        ledger = MagicMock()
        engine = CheckExecutionEngine(
            loader_registry=cast(Any, MagicMock()),
            audit_ledger=ledger,
        )
        candidate = _make_baseline()
        monkeypatch.setattr(
            engine,
            "_open_initialized_connection",
            lambda *args, **kwargs: (
                MagicMock(),
                SimpleNamespace(dialect="databricks"),
            ),
        )
        monkeypatch.setattr(
            engine, "_resolve_baseline", lambda *args, **kwargs: (candidate, True)
        )
        suite = _make_suite(
            checks=(
                PluginCheckSpec(name="first_check", type="first_plugin"),
                PluginCheckSpec(name="invalid_check", type="invalid_plugin"),
                PluginCheckSpec(name="unavailable_check", type="unavailable_plugin"),
            )
        )

        run = engine.execute_suite(suite, fail_fast=True)

        assert events == [
            "construct_first",
            "construct_invalid",
            "construct_unavailable",
        ]
        assert run.exit_code is ExitCode.RUN_ERROR
        assert len(run.results) == 2
        assert run.results[0].reason_code is ReasonCode.CONFIGURATION_INVALID
        assert run.results[0].check_name == "invalid_check"
        assert run.results[1].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
        assert run.results[1].check_name == "unavailable_check"
        ledger.record_validation_run.assert_called_once()
        _, persisted_kwargs = ledger.record_validation_run.call_args
        assert persisted_kwargs["new_baseline"] is None

    def test_empty_scanner_scope_still_assesses_schema_with_existing_baseline(
        self, tmp_path
    ):
        target_path = tmp_path / "target.csv"
        target_path.write_text("id\n1\n", encoding="utf-8")
        suite = SuiteSpec(
            name="scanner",
            dataset=CsvDatasetSpec(
                name="orders_ds",
                path=target_path,
                header=0,
                filters=(CsvFilter(column="id", operator="IN", value=(999,)),),
            ),
            checks=(
                RowCountCheckSpec(name="rows", type="row_count", min_rows=1),
                SchemaRegressionCheckSpec(name="schema", type="schema_regression"),
            ),
        )
        engine = CheckExecutionEngine(
            schema_baseline=_make_baseline(),
            scan_scope=ScanScope(
                mkv_number="mkv-1042", request_ids=(), request_id_column="id"
            ),
        )

        run = engine.execute_suite(suite)

        assert [result.status for result in run.results] == [
            CheckStatus.FAILED,
            CheckStatus.PASSED,
        ]

    def test_within_table_checks_require_approved_relation(self) -> None:
        suite = _make_suite(
            checks=(
                ClusterDetectionCheckSpec(
                    name="cluster_check",
                    type="cluster_detection",
                    columns=("vendor",),
                ),
            )
        )

        with pytest.raises(
            CheckConfigurationError,
            match="require the shared approved baseline relation",
        ):
            CheckExecutionEngine().execute_suite(suite)

    def test_within_table_check_scans_approved_and_target_relations(
        self, tmp_path
    ) -> None:
        target_path = tmp_path / "target_records.csv"
        target_path.write_text(
            "vendor\nNorth\nNorth!\nBad  Place\n",
            encoding="utf-8",
        )
        approved_path = tmp_path / "approved_records.csv"
        approved_path.write_text(
            "vendor\nAcme\nAcme!\nBad  Value\n",
            encoding="utf-8",
        )

        target = CsvDatasetSpec(
            name="target_dataset",
            path=target_path,
            header=0,
        )
        approved = CsvDatasetSpec(
            name="approved_dataset",
            path=approved_path,
            header=0,
        )
        suite = SuiteSpec(
            name="within_table_scan_suite",
            dataset=target,
            checks=(
                ClusterDetectionCheckSpec(
                    name="cluster_check",
                    type="cluster_detection",
                    columns=("vendor",),
                    severity=Severity.WARNING,
                ),
                LevenshteinNearMatchCheckSpec(
                    name="levenshtein_check",
                    type="levenshtein_match",
                    columns=("vendor",),
                    severity=Severity.WARNING,
                ),
                DataPatternAnomalyCheckSpec(
                    name="pattern_check",
                    type="data_pattern_anomaly",
                    columns=("vendor",),
                    check_whitespace=True,
                    severity=Severity.WARNING,
                ),
            ),
        )

        run = CheckExecutionEngine(
            baseline_csv_spec=approved,
        ).execute_suite(suite)

        assert [result.check_name for result in run.results] == [
            "cluster_check__approved",
            "cluster_check",
            "levenshtein_check__approved",
            "levenshtein_check",
            "pattern_check__approved",
            "pattern_check",
        ]
        assert [result.metrics["scan_relation_role"] for result in run.results] == [
            "approved",
            "unapproved_target",
            "approved",
            "unapproved_target",
            "approved",
            "unapproved_target",
        ]
        assert all(result.status is CheckStatus.FAILED for result in run.results)
        assert run.results[0].metrics["scan_relation"] == "approved_dataset"
        assert run.results[1].metrics["scan_relation"] == "view_target_dataset"
        assert run.overall_status is CheckStatus.PASSED

        target_only_run = CheckExecutionEngine(
            baseline_csv_spec=approved,
            scan_approved_relation=False,
        ).execute_suite(suite)
        assert [result.check_name for result in target_only_run.results] == [
            "cluster_check",
            "levenshtein_check",
            "pattern_check",
        ]
        assert all(
            result.metrics["scan_relation_role"] == "unapproved_target"
            for result in target_only_run.results
        )

    def test_domain_rules_scan_approved_and_target_relations(self, tmp_path) -> None:
        target_path = tmp_path / "target_records.csv"
        target_path.write_text(
            "request_id,test_item,test_item_component,uom\nr-1,Test A,Part 1,g\n",
            encoding="utf-8",
        )
        approved_path = tmp_path / "approved_records.csv"
        approved_path.write_text(
            "request_id,test_item,test_item_component,uom\nr-2,Test A,Part 1,mg\n",
            encoding="utf-8",
        )
        target = CsvDatasetSpec(name="target_dataset", path=target_path, header=0)
        approved = CsvDatasetSpec(name="approved_dataset", path=approved_path, header=0)
        suite = SuiteSpec(
            name="domain_scan_suite",
            dataset=target,
            checks=(
                DomainRuleScanCheckSpec(
                    name="domain_check",
                    type="domain_rule_scan",
                ),
            ),
        )

        run = CheckExecutionEngine(baseline_csv_spec=approved).execute_suite(suite)

        assert [result.check_name for result in run.results] == [
            "domain_check__approved",
            "domain_check",
        ]
        assert [result.check_type for result in run.results] == [
            "DomainRuleScanCheck",
            "DomainRuleScanCheck",
        ]
        assert [result.metrics["scan_relation_role"] for result in run.results] == [
            "approved",
            "unapproved_target",
        ]
        assert [result.status for result in run.results] == [
            CheckStatus.PASSED,
            CheckStatus.FAILED,
        ]
        assert run.results[1].metrics["issue_counts"] == {"UOM_MISMATCH": 1}

    def test_dataset_override_and_ledger_persistence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_unit_execution(monkeypatch)
        recorded: dict[str, Any] = {}
        chk_cls = _make_check_cls(recorded)
        created = _make_baseline(version=1)
        monkeypatch.setattr(
            ee_mod, "build_first_run_baseline", MagicMock(return_value=created)
        )
        ledger = MagicMock()
        ledger.latest_baseline.return_value = None

        engine = CheckExecutionEngine(
            registry=cast(Any, _DictRegistry({"not_null": chk_cls})),
            loader_registry=cast(Any, MagicMock()),
            audit_ledger=ledger,
        )
        suite = _make_suite(dataset_name="base_ds", table_name="base_tbl")
        override = DuckDBDatasetSpec(name="ovr_ds", table_name="ovr_tbl")

        run = engine.execute_suite(suite, dataset_spec=override)

        assert run.dataset_name == "ovr_ds"
        _, kw = ledger.record_validation_run.call_args
        assert kw["new_baseline"].source_run_id == run.run_id

    def test_conflict_retry_success_exhaustion_and_missing_winner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_unit_execution(monkeypatch)
        recorded: dict[str, Any] = {}
        chk_cls = _make_check_cls(recorded)
        initial = _make_baseline(version=1)
        winner = _make_baseline(version=2)
        monkeypatch.setattr(
            ee_mod, "build_first_run_baseline", MagicMock(return_value=initial)
        )

        # 1. Retry succeeds with winner baseline
        ledger_ok = MagicMock()
        ledger_ok.latest_baseline.side_effect = [None, winner]
        ledger_ok.record_validation_run.side_effect = [
            BaselineConflictError("race"),
            None,
        ]
        eng_ok = CheckExecutionEngine(
            registry=cast(Any, _DictRegistry({"cross_table_comparison": chk_cls})),
            loader_registry=cast(Any, MagicMock()),
            audit_ledger=ledger_ok,
        )
        cmp_suite = _make_suite(
            checks=(
                CrossTableComparisonCheckSpec(
                    name="cmp",
                    type="cross_table_comparison",
                    baseline_table="ref_tbl",
                    dedup_key_fields=("mkv_number",),
                    metadata_fields=("supply_chain_stage",),
                    compare_columns=("val",),
                ),
            )
        )
        eng_ok.execute_suite(cmp_suite)
        assert recorded["kwargs"] == {}

        # 2. Retry fails when winner is None
        ledger_none = MagicMock()
        ledger_none.latest_baseline.side_effect = [None, None]
        ledger_none.record_validation_run.side_effect = BaselineConflictError("race")
        eng_none = CheckExecutionEngine(
            registry=cast(Any, _DictRegistry({"cross_table_comparison": chk_cls})),
            loader_registry=cast(Any, MagicMock()),
            audit_ledger=ledger_none,
        )
        with pytest.raises(BaselineConflictError):
            eng_none.execute_suite(cmp_suite)

        # 3. Exhausts _MAX_BASELINE_CONFLICT_RETRIES
        ledger_exp = MagicMock()
        ledger_exp.latest_baseline.side_effect = [None, winner, winner]
        ledger_exp.record_validation_run.side_effect = BaselineConflictError("race")
        eng_exp = CheckExecutionEngine(
            registry=cast(Any, _DictRegistry({"cross_table_comparison": chk_cls})),
            loader_registry=cast(Any, MagicMock()),
            audit_ledger=ledger_exp,
        )
        with pytest.raises(BaselineConflictError):
            eng_exp.execute_suite(cmp_suite)
        assert (
            ledger_exp.record_validation_run.call_count
            == _MAX_BASELINE_CONFLICT_RETRIES
        )

    def test_timestamps_and_spec_sha256_on_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_unit_execution(monkeypatch)
        recorded: dict[str, Any] = {}
        chk_cls = _make_check_cls(recorded)

        t0 = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(seconds=1)
        t2 = t0 + timedelta(seconds=3)
        seq = iter([t0, t1, t2])

        class _Clock:
            @staticmethod
            def now(tz: Any = None) -> datetime:
                _ = tz
                return next(seq)

        monkeypatch.setattr(ee_mod, "datetime", _Clock)
        suite = _make_suite(suite_name="s_meta", dataset_name="d_meta")
        engine = CheckExecutionEngine(
            registry=cast(Any, _DictRegistry({"not_null": chk_cls})),
            loader_registry=cast(Any, MagicMock()),
        )

        run = engine.execute_suite(suite)
        assert run.suite_name == "s_meta"
        assert run.dataset_name == "d_meta"
        assert run.spec_sha256 == CheckExecutionEngine._calculate_spec_hash(suite)
        assert run.started_at == t1
        assert run.finished_at == t2
