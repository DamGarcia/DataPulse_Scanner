from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import duckdb
import pytest

from datapulse.context.sources import duckdb_source as duckdb_source_module
from datapulse.context.sources.duckdb_source import (
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    SqlExecutionPolicy,
)
from datapulse.coordinator import check_execution_engine as ee_mod
from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckValidationError
from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.dataset_loader import (
    BaseDatasetLoader,
    DatasetLoaderRegistry,
    DuckDBDatasetLoader,
)
from datapulse.spec.specifications import (
    ClusterDetectionCheckSpec,
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
    DomainRuleScanCheckSpec,
    DuckDBDatasetSpec,
    LevenshteinNearMatchCheckSpec,
    NotNullCheckSpec,
    PluginCheckSpec,
    RowCountCheckSpec,
    SuiteSpec,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class _SpyLoader(BaseDatasetLoader):
    def __init__(
        self, fn: Callable[[Any, duckdb.DuckDBPyConnection, str], None]
    ) -> None:
        super().__init__()
        self._fn = fn

    def register_view(
        self, spec: Any, con: duckdb.DuckDBPyConnection, view_name: str
    ) -> None:
        self._fn(spec, con, view_name)


def _registry_with_loader(
    fn: Callable[[Any, duckdb.DuckDBPyConnection, str], None],
) -> DatasetLoaderRegistry:
    class _Loader(_SpyLoader):
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            super().__init__(fn)

    reg = DatasetLoaderRegistry(register_placeholders=False)
    reg.register(DuckDBDatasetSpec, _Loader)
    return reg


def _make_suite(checks: tuple[Any, ...] | None = None) -> SuiteSpec:
    return SuiteSpec(
        name="int_suite",
        dataset=DuckDBDatasetSpec(name="int_ds", table_name="src_tbl"),
        checks=checks
        or (
            NotNullCheckSpec(name="c1", type="not_null", columns=("id",)),
            NotNullCheckSpec(name="c2", type="not_null", columns=("id",)),
        ),
    )


def _patch_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ee_mod.QualityGateExecutionContext,
        "initialize_context",
        staticmethod(MagicMock),
    )


def test_plugin_factory_cannot_return_a_check_with_overridden_lifecycle(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    class PluginCheck(BaseCheck):
        @classmethod
        def from_spec(cls, spec: Any, **kwargs: Any) -> BaseCheck:
            return OverridingCheck(name=spec.name, severity=spec.severity)

        def pre_check(self, context: Any) -> None:
            calls.append("pre_check")

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            calls.append("run_check")
            return CheckStatus.PASSED, None, "ok", {}

    class OverridingCheck(PluginCheck):
        def evaluate(self, context: Any) -> CheckResult:
            calls.append("override")
            return CheckResult(
                check_name=self.name,
                check_type="OverridingCheck",
                severity=self.severity,
                status=CheckStatus.PASSED,
                reason_code=None,
                message="ok",
                metrics={},
                duration_ms=0,
            )

    csv_path = tmp_path / "input.csv"
    csv_path.write_text("id\n1\n", encoding="utf-8")
    suite = SuiteSpec(
        name="plugin_suite",
        dataset=CsvDatasetSpec(name="data", path=csv_path, header=True),
        checks=(PluginCheckSpec(name="plugin", type="custom_plugin"),),
    )
    registry = CheckRegistry()
    registry.register("custom_plugin", PluginCheck)

    run = CheckExecutionEngine(registry=registry).execute_suite(suite)

    assert calls == []
    assert run.results[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "evaluate" in run.results[0].message


def test_plugin_factory_must_return_a_check_instance(tmp_path: Path) -> None:
    class PluginCheck(BaseCheck):
        @classmethod
        def from_spec(cls, spec: Any, **kwargs: Any) -> Any:
            return object()

        def pre_check(self, context: Any) -> None:
            pass

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            return CheckStatus.PASSED, None, "ok", {}

    csv_path = tmp_path / "input.csv"
    csv_path.write_text("id\n1\n", encoding="utf-8")
    suite = SuiteSpec(
        name="plugin_suite",
        dataset=CsvDatasetSpec(name="data", path=csv_path, header=True),
        checks=(PluginCheckSpec(name="plugin", type="custom_plugin"),),
    )
    registry = CheckRegistry()
    registry.register("custom_plugin", PluginCheck)

    run = CheckExecutionEngine(registry=registry).execute_suite(suite)

    assert run.results[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "must return an instance" in run.results[0].message


def test_plugin_factory_checks_shared_columns_before_hooks(tmp_path: Path) -> None:
    calls: list[str] = []

    class PluginCheck(BaseCheck):
        @classmethod
        def from_spec(cls, spec: Any, **kwargs: Any) -> PluginCheck:
            return cls(name=spec.name, severity=spec.severity)

        def pre_check(self, context: Any) -> None:
            calls.append("pre_check")

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            calls.append("run_check")
            return CheckStatus.PASSED, None, "ok", {}

    csv_path = tmp_path / "input.csv"
    csv_path.write_text("id\n1\n", encoding="utf-8")
    suite = SuiteSpec(
        name="plugin_suite",
        dataset=CsvDatasetSpec(name="data", path=csv_path, header=True),
        checks=(
            PluginCheckSpec(name="plugin", type="custom_plugin", columns=("missing",)),
            RowCountCheckSpec(name="rows", type="row_count"),
        ),
    )
    registry = CheckRegistry()
    registry.register("custom_plugin", PluginCheck)

    run = CheckExecutionEngine(registry=registry).execute_suite(suite)

    assert [result.status for result in run.results] == [
        CheckStatus.FAILED,
        CheckStatus.PASSED,
    ]
    assert run.results[0].reason_code == ReasonCode.COLUMN_MISSING
    assert run.results[0].metrics["error_details"]["missing_columns"] == ["missing"]
    assert calls == []


def test_databricks_missing_columns_do_not_execute_check_query() -> None:
    queries: list[str] = []

    class Cursor:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self.rows = rows

        def fetchone(self) -> tuple[Any, ...] | None:
            return self.rows[0] if self.rows else None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return self.rows

    class Warehouse:
        def execute(self, query: str) -> Cursor:
            queries.append(query)
            if query.startswith("DESCRIBE DETAIL"):
                return Cursor([("delta",)])
            if query.startswith("DESCRIBE HISTORY"):
                return Cursor([(1,)])
            if query == "SELECT session_user()":
                return Cursor([("test_user",)])
            if query.startswith("CREATE OR REPLACE TEMPORARY VIEW"):
                return Cursor([])
            if query.startswith("DESCRIBE "):
                return Cursor([("id", "BIGINT")])
            raise AssertionError(f"Unexpected query: {query}")

        def close(self) -> None:
            pass

    suite = SuiteSpec(
        name="missing_columns",
        dataset=DatabricksDatasetSpec(
            name="data", catalog="main", schema="quality", table_name="records"
        ),
        checks=(
            NotNullCheckSpec(
                name="required", type="not_null", columns=("missing_a", "missing_b")
            ),
        ),
    )
    run = CheckExecutionEngine(
        databricks_engine_factory=Warehouse,
        profile_name="test_profile",
        profile_sha256="a" * 64,
    ).execute_suite(suite)

    assert run.results[0].status == CheckStatus.FAILED
    assert run.results[0].reason_code == ReasonCode.COLUMN_MISSING
    assert run.results[0].metrics["error_details"]["missing_columns"] == [
        "missing_a",
        "missing_b",
    ]
    assert run.results[0].metrics["error_details"]["available_columns"] == ["id"]
    assert not any(
        query.lstrip().upper().startswith("SELECT COUNT") for query in queries
    )


def test_existing_suite_preserves_its_audit_fingerprint() -> None:
    def register_view(spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
        con.execute(f'CREATE VIEW "{view}" AS SELECT 1 AS name, 2 AS other')

    suite = SuiteSpec(
        name="hash_compatibility",
        dataset=DuckDBDatasetSpec(name="data", table_name="source"),
        checks=(NotNullCheckSpec(name="required", type="not_null", columns=("name",)),),
    )

    run = CheckExecutionEngine(
        loader_registry=_registry_with_loader(register_view)
    ).execute_suite(suite)

    assert (
        run.spec_sha256
        == "95f70b21d898d0319e3b50abaaf1abf3220918d7d01a4fb12081781ff26146ec"
    )

    changed_suite = SuiteSpec(
        name="hash_compatibility",
        dataset=suite.dataset,
        checks=(
            NotNullCheckSpec(
                name="required",
                type="not_null",
                columns=("name",),
                exclude_columns=("other",),
            ),
        ),
    )
    changed_run = CheckExecutionEngine(
        loader_registry=_registry_with_loader(register_view)
    ).execute_suite(changed_suite)
    assert changed_run.spec_sha256 != run.spec_sha256


def test_plugin_column_selection_changes_legacy_audit_fingerprint() -> None:
    class PluginCheck(BaseCheck):
        def pre_check(self, context: Any) -> None:
            pass

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            return CheckStatus.PASSED, None, "ok", {}

    def register_view(spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
        con.execute(f'CREATE VIEW "{view}" AS SELECT 1 AS name')

    registry = CheckRegistry()
    registry.register("custom_plugin", PluginCheck)
    engine = CheckExecutionEngine(
        registry=registry, loader_registry=_registry_with_loader(register_view)
    )
    dataset = DuckDBDatasetSpec(name="data", table_name="source")
    legacy = SuiteSpec(
        name="plugin_hash",
        dataset=dataset,
        checks=(PluginCheckSpec(name="custom", type="custom_plugin"),),
    )
    selected = SuiteSpec(
        name="plugin_hash",
        dataset=dataset,
        checks=(
            PluginCheckSpec(name="custom", type="custom_plugin", columns=("name",)),
        ),
    )

    legacy_run = engine.execute_suite(legacy)
    selected_run = engine.execute_suite(selected)

    assert (
        legacy_run.spec_sha256
        == "a5738e2e0012de5f7e0472c04977112463f2cfb2caca8c827aca1e445b38609b"
    )
    assert selected_run.spec_sha256 != legacy_run.spec_sha256


def test_plugin_instance_cannot_replace_the_lifecycle(tmp_path: Path) -> None:
    calls: list[str] = []

    class PluginCheck(BaseCheck):
        def __init__(self, name: str, severity: Severity) -> None:
            super().__init__(name, severity)
            setattr(self, "evaluate", lambda context: calls.append("override"))

        def pre_check(self, context: Any) -> None:
            calls.append("pre_check")

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            calls.append("run_check")
            return CheckStatus.PASSED, None, "ok", {}

    csv_path = tmp_path / "input.csv"
    csv_path.write_text("id\n1\n", encoding="utf-8")
    suite = SuiteSpec(
        name="plugin_suite",
        dataset=CsvDatasetSpec(name="data", path=csv_path, header=True),
        checks=(PluginCheckSpec(name="plugin", type="custom_plugin"),),
    )
    registry = CheckRegistry()
    registry.register("custom_plugin", PluginCheck)

    run = CheckExecutionEngine(registry=registry).execute_suite(suite)

    assert calls == []
    assert run.results[0].reason_code is ReasonCode.PLUGIN_LOAD_FAILED
    assert "evaluate" in run.results[0].message


@pytest.mark.parametrize(
    ("fail_pre_check", "expected_status", "expected_calls"),
    [
        (False, CheckStatus.PASSED, ["pre_check", "run_check", "post_check"]),
        (True, CheckStatus.FAILED, ["pre_check"]),
    ],
)
@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
def test_engine_uses_base_lifecycle_after_all_checks_are_constructed(
    tmp_path: Path,
    fail_pre_check: bool,
    expected_status: CheckStatus,
    expected_calls: list[str],
    dialect: str,
) -> None:
    calls: list[str] = []
    constructed: list[BaseCheck] = []

    class FirstCheck(BaseCheck):
        def __init__(self, name: str, severity: Severity) -> None:
            super().__init__(name, severity)
            constructed.append(self)

        def pre_check(self, context: Any) -> None:
            calls.append("pre_check")
            if fail_pre_check:
                raise CheckValidationError("missing prerequisite")

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            calls.append("run_check")
            return CheckStatus.PASSED, None, "ok", {}

        def post_check(self, context: Any, result: CheckResult) -> CheckResult:
            calls.append("post_check")
            return result

    class SecondCheck(BaseCheck):
        def __init__(self, name: str, severity: Severity) -> None:
            super().__init__(name, severity)

            def replacement(context: Any) -> CheckResult:
                calls.append("override")
                return CheckResult(
                    check_name="first",
                    check_type="FirstCheck",
                    severity=Severity.CRITICAL,
                    status=CheckStatus.PASSED,
                    reason_code=None,
                    message="ok",
                    metrics={},
                    duration_ms=0,
                )

            setattr(constructed[0], "evaluate", replacement)

        def pre_check(self, context: Any) -> None:
            pass

        def run_check(
            self, context: Any
        ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
            return CheckStatus.PASSED, None, "ok", {}

    class Cursor:
        def __init__(self, row: tuple[Any, ...] | None = None) -> None:
            self.row = row

        def fetchone(self) -> tuple[Any, ...] | None:
            return self.row

    class Warehouse:
        def execute(self, query: str) -> Cursor:
            if query.startswith("DESCRIBE DETAIL"):
                return Cursor(("delta",))
            if query.startswith("DESCRIBE HISTORY"):
                return Cursor((1,))
            if query == "SELECT session_user()":
                return Cursor(("test_user",))
            if query.startswith("CREATE OR REPLACE TEMPORARY VIEW"):
                return Cursor()
            raise AssertionError(f"Unexpected query: {query}")

        def close(self) -> None:
            pass

    dataset: CsvDatasetSpec | DatabricksDatasetSpec
    if dialect == "duckdb":
        csv_path = tmp_path / "input.csv"
        csv_path.write_text("id\n1\n", encoding="utf-8")
        dataset = CsvDatasetSpec(name="data", path=csv_path, header=True)
    else:
        dataset = DatabricksDatasetSpec(
            name="data", catalog="main", schema="quality", table_name="records"
        )
    suite = SuiteSpec(
        name="plugin_suite",
        dataset=dataset,
        checks=(
            PluginCheckSpec(name="first", type="first_plugin"),
            PluginCheckSpec(name="second", type="second_plugin"),
        ),
    )
    registry = CheckRegistry()
    registry.register("first_plugin", FirstCheck)
    registry.register("second_plugin", SecondCheck)

    engine = CheckExecutionEngine(
        registry=registry,
        databricks_engine_factory=Warehouse if dialect == "databricks" else None,
        profile_name="test_profile",
        profile_sha256="a" * 64,
    )
    run = engine.execute_suite(suite)

    assert [result.status for result in run.results] == [
        expected_status,
        CheckStatus.PASSED,
    ]
    assert calls == expected_calls


class TestDuckDBConnectionAndRegistryIntegration:
    def test_cross_table_uses_resolved_external_duckdb_catalog(
        self,
        tmp_path: Path,
    ) -> None:
        db_path = tmp_path / "DuckDB_TestDB.db"
        with duckdb.connect(str(db_path)) as con:
            con.execute(
                "CREATE TABLE stability_results (dedup_key VARCHAR, vendor VARCHAR)"
            )
            con.execute("INSERT INTO stability_results VALUES ('key-1', 'Example')")

        loader_registry = DatasetLoaderRegistry()
        loader_registry.register(
            DuckDBDatasetSpec,
            partial(
                DuckDBDatasetLoader,
                path_policy=DatabasePathPolicy(approved_directories=(tmp_path,)),
                provenance_policy=DatabaseProvenancePolicy(
                    allow_external_databases=True,
                    approved_producers=frozenset({"test"}),
                    require_approved_producer=True,
                    require_sha256_verification=True,
                    reject_world_writable=False,
                    reject_group_writable=False,
                ),
                source_producer="test",
                expected_sha256=hashlib.sha256(db_path.read_bytes()).hexdigest(),
            ),
            allow_override=True,
        )
        suite = SuiteSpec(
            name="cross_table_suite",
            dataset=DuckDBDatasetSpec(
                name="stability_results",
                database=db_path,
                schema="main",
                table_name="stability_results",
            ),
            checks=(
                CrossTableComparisonCheckSpec(
                    name="cross_table",
                    type="cross_table_comparison",
                    baseline_table="DuckDB_TestDB.main.stability_results",
                    dedup_key_fields=("dedup_key",),
                    metadata_fields=("vendor",),
                ),
            ),
        )

        run = CheckExecutionEngine(loader_registry=loader_registry).execute_suite(suite)

        assert [(r.check_name, r.status, r.reason_code) for r in run.results] == [
            ("cross_table", CheckStatus.PASSED, None)
        ]

    @pytest.mark.parametrize(
        ("catalog", "table", "baseline_status", "baseline_reason"),
        [
            ("DuckDB_TestDB", "stability_results", CheckStatus.PASSED, None),
            (
                "OtherCatalog",
                "stability_results",
                CheckStatus.ERROR,
                ReasonCode.DATASET_NOT_FOUND,
            ),
            (
                "DuckDB_TestDB",
                "missing_results",
                CheckStatus.ERROR,
                ReasonCode.DATASET_NOT_FOUND,
            ),
        ],
    )
    def test_external_duckdb_qualified_baseline_is_scanned(
        self,
        tmp_path: Path,
        catalog: str,
        table: str,
        baseline_status: CheckStatus,
        baseline_reason: ReasonCode | None,
    ) -> None:
        db_path = tmp_path / "DuckDB_TestDB.db"
        with duckdb.connect(str(db_path)) as con:
            con.execute("CREATE TABLE stability_results (vendor VARCHAR)")
            con.execute("INSERT INTO stability_results VALUES ('Example')")

        loader_registry = DatasetLoaderRegistry()
        loader_registry.register(
            DuckDBDatasetSpec,
            partial(
                DuckDBDatasetLoader,
                path_policy=DatabasePathPolicy(approved_directories=(tmp_path,)),
                provenance_policy=DatabaseProvenancePolicy(
                    allow_external_databases=True,
                    approved_producers=frozenset({"test"}),
                    require_approved_producer=True,
                    require_sha256_verification=True,
                    reject_world_writable=False,
                    reject_group_writable=False,
                ),
                source_producer="test",
                expected_sha256=hashlib.sha256(db_path.read_bytes()).hexdigest(),
            ),
            allow_override=True,
        )
        suite = SuiteSpec(
            name="test_suite",
            dataset=DuckDBDatasetSpec(
                name="stability_results",
                database=db_path,
                schema="main",
                table_name="stability_results",
            ),
            checks=(
                ClusterDetectionCheckSpec(
                    name="cluster", type="cluster_detection", columns=("vendor",)
                ),
                LevenshteinNearMatchCheckSpec(
                    name="near_match", type="levenshtein_match", columns=("vendor",)
                ),
                DomainRuleScanCheckSpec(
                    name="domain_rule_scan",
                    type="domain_rule_scan",
                    uom_comparison_table=f"{catalog}.main.{table}",
                ),
            ),
        )

        run = CheckExecutionEngine(loader_registry=loader_registry).execute_suite(suite)

        assert [(r.check_name, r.status, r.reason_code) for r in run.results] == [
            ("cluster__approved", baseline_status, baseline_reason),
            ("cluster", CheckStatus.PASSED, None),
            ("near_match__approved", baseline_status, baseline_reason),
            ("near_match", CheckStatus.PASSED, None),
            ("domain_rule_scan__approved", baseline_status, baseline_reason),
            ("domain_rule_scan", CheckStatus.PASSED, None),
        ]

    def test_execute_suite_rejects_sql_before_external_database_access(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        loader_registry = DatasetLoaderRegistry()
        loader_registry.register(
            DuckDBDatasetSpec,
            partial(DuckDBDatasetLoader, sql_policy=SqlExecutionPolicy()),
            allow_override=True,
        )
        engine = CheckExecutionEngine(loader_registry=loader_registry)
        suite = _make_suite().model_copy(
            update={
                "dataset": DuckDBDatasetSpec(
                    name="sql_source",
                    database=tmp_path / "source.duckdb",
                    sql_query="SELECT 1 AS id",
                )
            }
        )

        def unexpected_database_resolution(*args: Any, **kwargs: Any) -> None:
            pytest.fail("SQL policy must run before external database resolution")

        monkeypatch.setattr(
            duckdb_source_module,
            "_resolve_approved_database_path",
            unexpected_database_resolution,
        )

        with pytest.raises(PermissionError, match="custom SQL execution is disabled"):
            engine.execute_suite(suite)

    def test_open_initialized_connection_registers_view_and_cleans_on_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_ctx(monkeypatch)

        def _load_view(spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
            del spec
            con.execute(f"CREATE OR REPLACE TEMP VIEW {view} AS SELECT 42 AS id")

        loader_reg = _registry_with_loader(_load_view)
        engine = CheckExecutionEngine(loader_registry=loader_reg)
        suite = _make_suite()

        con, _ = engine._open_initialized_connection(
            suite, suite.dataset, "view_int_ds"
        )
        try:
            assert con.execute("SELECT id FROM view_int_ds").fetchone() == (42,)
        finally:
            con.close()

        closed = {"flag": False}
        orig_connect = duckdb.connect

        class _ConnProxy:
            def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
                self._inner = inner

            def execute(self, *a: Any, **kw: Any) -> Any:
                return self._inner.execute(*a, **kw)

            def close(self) -> None:
                closed["flag"] = True
                self._inner.close()

        monkeypatch.setattr(
            duckdb, "connect", lambda *a, **kw: _ConnProxy(orig_connect(*a, **kw))
        )

        def _fail(spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
            raise RuntimeError("loader failure")

        failing_engine = CheckExecutionEngine(
            loader_registry=_registry_with_loader(_fail)
        )
        with pytest.raises(RuntimeError, match="loader failure"):
            failing_engine._open_initialized_connection(
                suite, suite.dataset, "view_err"
            )
        assert closed["flag"] is True


class TestCheckExecutionFailFastAndTimeoutIntegration:
    def test_interrupt_fail_fast_and_connection_recycling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_ctx(monkeypatch)

        def load_view(spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
            del spec
            con.execute(f"CREATE OR REPLACE TEMP VIEW {view} AS SELECT 1 AS id")

        loader_reg = _registry_with_loader(load_view)

        class _Check(BaseCheck):
            @classmethod
            def from_spec(cls, spec: Any, **kwargs: Any):
                del spec, kwargs
                return cls(name="ok_chk", severity=Severity.CRITICAL)

            def pre_check(self, context: Any) -> None:
                return None

            def run_check(
                self, context: Any
            ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                return (CheckStatus.PASSED, None, "ok", {})

        class _FakeReg:
            def resolve(self, check_type: str) -> Any:
                return _Check

        suite = _make_suite()

        # Timeout on first check with fail_fast=True stops immediately
        monkeypatch.setattr(
            ee_mod,
            "execute_with_timeout",
            lambda con, op, *, max_execution_seconds: (_ for _ in ()).throw(
                duckdb.InterruptException("timed out")
            ),
        )
        eng_ff = CheckExecutionEngine(
            registry=cast(Any, _FakeReg()),
            loader_registry=loader_reg,
            max_execution_seconds=0.5,
        )
        _, _, ff_results, setup_failed = eng_ff._run_checks_once(
            suite, suite.dataset, None, fail_fast=True
        )
        assert setup_failed is False
        assert len(ff_results) == 1
        assert ff_results[0].status is CheckStatus.ERROR
        assert ff_results[0].reason_code == ReasonCode.ENGINE_ERROR

        # Timeout on first check with fail_fast=False recycles connection and runs second check
        calls = {"n": 0}
        opened: list[Any] = []
        real_connect = duckdb.connect

        class _ConnSpy:
            def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
                self._inner = inner
                opened.append(self)

            def execute(self, *a: Any, **kw: Any) -> Any:
                return self._inner.execute(*a, **kw)

            def close(self) -> None:
                self._inner.close()

        monkeypatch.setattr(
            duckdb, "connect", lambda *a, **kw: _ConnSpy(real_connect(*a, **kw))
        )

        def _timeout_once(con: Any, op: Any, *, max_execution_seconds: float) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise duckdb.InterruptException("first check interrupted")
            return op(con)

        monkeypatch.setattr(ee_mod, "execute_with_timeout", _timeout_once)
        eng_cont = CheckExecutionEngine(
            registry=cast(Any, _FakeReg()),
            loader_registry=loader_reg,
            max_execution_seconds=0.5,
        )
        _, _, cont_results, setup_failed = eng_cont._run_checks_once(
            suite, suite.dataset, None, fail_fast=False
        )
        assert setup_failed is False
        assert len(cont_results) == 2
        assert cont_results[0].status is CheckStatus.ERROR
        assert cont_results[1].status is CheckStatus.PASSED
        assert len(opened) == 2

    def test_baseline_resolution_error_closes_init_connection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_ctx(monkeypatch)
        monkeypatch.setattr(
            ee_mod,
            "execute_with_timeout",
            lambda con, op, *, max_execution_seconds: op(con),
        )

        def _load_view(_spec: Any, con: duckdb.DuckDBPyConnection, view: str) -> None:
            con.execute(f"CREATE OR REPLACE TEMP VIEW {view} AS SELECT 1 AS id")

        loader_reg = _registry_with_loader(_load_view)
        closed = {"flag": False}
        real_connect = duckdb.connect

        class _Conn:
            def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
                self._inner = inner

            def execute(self, *a: Any, **kw: Any) -> Any:
                return self._inner.execute(*a, **kw)

            def close(self) -> None:
                closed["flag"] = True
                self._inner.close()

        monkeypatch.setattr(
            duckdb, "connect", lambda *a, **kw: _Conn(real_connect(*a, **kw))
        )

        ledger = MagicMock()
        ledger.latest_baseline.side_effect = RuntimeError("ledger down")
        engine = CheckExecutionEngine(loader_registry=loader_reg, audit_ledger=ledger)

        with pytest.raises(RuntimeError, match="ledger down"):
            engine.execute_suite(_make_suite())
        assert closed["flag"] is True
