from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, cast
from unittest.mock import MagicMock

import duckdb
import pytest

from datapulse.context.sources import duckdb_source as duckdb_source_module
from datapulse.context.sources.duckdb_source import SqlExecutionPolicy
from datapulse.coordinator import execution_engine as ee_mod
from datapulse.coordinator.execution_engine import ExecutionEngine
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.dataset_loader import (
    BaseDatasetLoader,
    DatasetLoaderRegistry,
    DuckDBDatasetLoader,
)
from datapulse.spec.specifications import (
    DuckDBDatasetSpec,
    NotNullCheckSpec,
    SuiteSpec,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

class _SpyLoader(BaseDatasetLoader):
    def __init__(self, fn: Callable[[Any, duckdb.DuckDBPyConnection, str], None]) -> None:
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


class TestDuckDBConnectionAndRegistryIntegration:
    def test_execute_suite_rejects_sql_before_external_database_access(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        loader_registry = DatasetLoaderRegistry()
        loader_registry.register(
            DuckDBDatasetSpec,
            partial(DuckDBDatasetLoader, sql_policy=SqlExecutionPolicy()),
            allow_override=True,
        )
        engine = ExecutionEngine(loader_registry=loader_registry)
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
        engine = ExecutionEngine(loader_registry=loader_reg)
        suite = _make_suite()

        con, _ = engine._open_initialized_connection(suite, suite.dataset, "view_int_ds")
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

        failing_engine = ExecutionEngine(loader_registry=_registry_with_loader(_fail))
        with pytest.raises(RuntimeError, match="loader failure"):
            failing_engine._open_initialized_connection(suite, suite.dataset, "view_err")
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

            def run_check(self, context: Any) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
                return (CheckStatus.PASSED, None, "ok", {})

            def evaluate(self, context: Any) -> CheckResult:
                return CheckResult(
                    check_name="ok_chk",
                    check_type="not_null",
                    severity=Severity.CRITICAL,
                    status=CheckStatus.PASSED,
                    reason_code=None,
                    message="ok",
                    metrics={},
                    duration_ms=1,
                )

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
        eng_ff = ExecutionEngine(
            registry=cast(Any, _FakeReg()),
            loader_registry=loader_reg,
            max_execution_seconds=0.5,
        )
        _, _, ff_results = eng_ff._run_checks_once(suite, suite.dataset, None, fail_fast=True)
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

        def _timeout_once(
        con: Any, op: Any, *, max_execution_seconds: float) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise duckdb.InterruptException("first check interrupted")
            return op(con)

        monkeypatch.setattr(ee_mod, "execute_with_timeout", _timeout_once)
        eng_cont = ExecutionEngine(
            registry=cast(Any, _FakeReg()),
            loader_registry=loader_reg,
            max_execution_seconds=0.5,
        )
        _, _, cont_results = eng_cont._run_checks_once(
            suite, suite.dataset, None, fail_fast=False
        )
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
        engine = ExecutionEngine(loader_registry=loader_reg, audit_ledger=ledger)

        with pytest.raises(RuntimeError, match="ledger down"):
            engine.execute_suite(_make_suite())
        assert closed["flag"] is True
