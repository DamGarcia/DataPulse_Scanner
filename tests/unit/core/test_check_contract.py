"""Unit tests for BaseCheck lifecycle orchestration, validation, and data integrity.

Verifies:
    - Pre-check, run-check, and post-check lifecycle execution contracts.
    - Exception classification and failure-stage identification.
    - Execution output validation and malformed return handling.
    - Runtime dependency and plugin specification validation.
    - Metrics normalization, ownership, and reserved-key isolation.
    - Diagnostic preservation and engine-managed telemetry integrity.
    - Integration with real and mocked execution contexts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import pytest

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckValidationError
from datapulse.core.check_result import CheckResult
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.specifications import (
    CheckSpec,
    CsvDatasetSpec,
    PluginCheckSpec,
)
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
)


def _seed_contract_view(con: Any) -> None:
    """Seed the BaseCheck contract module's relevant sample view."""
    con.execute(
        "CREATE TABLE source_data (id INTEGER, name VARCHAR, department VARCHAR)"
    )
    con.execute(
        """
        INSERT INTO source_data VALUES
            (1, 'Alice', 'IT'),
            (2, 'Bob', 'HR'),
            (3, 'Charlie', 'IT'),
            (4, 'David', 'Finance')
        """
    )
    con.execute("CREATE VIEW target_view AS SELECT * FROM source_data")


# ============================================================================
# Test Doubles & Builders
# ============================================================================


class _StubCheck(BaseCheck):
    """Configurable concrete check for testing BaseCheck contracts."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        *,
        pre_fn: Any = None,
        run_fn: Any = None,
        post_fn: Any = None,
        extra_param: str = "default",
    ) -> None:
        super().__init__(name=name, severity=severity)
        self._pre_fn = pre_fn
        self._run_fn = run_fn
        self._post_fn = post_fn
        self.extra_param = extra_param

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        if self._pre_fn is not None:
            self._pre_fn(context)

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        if self._run_fn is not None:
            return self._run_fn(context)

        return (
            CheckStatus.PASSED,
            None,
            "ok",
            {
                "rows_checked": 4,
                "stage_timings_ms": {"fake": 999},
                "error_message": "spoof",
            },
        )

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        if self._post_fn is not None:
            return self._post_fn(context, result)
        return result


def make_plugin_spec(**overrides: Any) -> PluginCheckSpec:
    """Build a valid PluginCheckSpec with optional field overrides."""
    payload: dict[str, Any] = {
        "name": "sample_plugin_check",
        "severity": Severity.WARNING,
        "type": "custom_plugin",
        "params": {"extra_param": "from_spec"},
    }
    payload.update(overrides)
    return PluginCheckSpec(**payload)


def test_plugin_spec_missing_columns_fail_before_plugin_hooks(con) -> None:
    _seed_contract_view(con)
    spec = make_plugin_spec(columns=("id", "missing_a", "missing_b"))
    check = _StubCheck.from_spec(spec)

    result = check.evaluate(build_runtime_context(con, "target_view"))

    assert_check_outcome(
        result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
    )
    assert result.metrics["error_details"]["missing_columns"] == [
        "missing_a",
        "missing_b",
    ]
    assert result.metrics["error_details"]["available_columns"] == [
        "department",
        "id",
        "name",
    ]
    assert result.metrics["failed_stage"] == "pre_check"


@pytest.mark.parametrize(
    ("columns", "exclusions", "expected"),
    [
        (None, (), ["department", "id", "name"]),
        (None, ("department",), ["id", "name"]),
        (("id", "missing"), ("missing",), ["id"]),
    ],
)
def test_plugin_receives_resolved_column_selection(
    con, columns, exclusions, expected
) -> None:
    class SelectionCheck(_StubCheck):
        def run_check(self, context: QualityGateExecutionContext):
            return CheckStatus.PASSED, None, "ok", {"columns": context.selected_columns}

    _seed_contract_view(con)
    spec = make_plugin_spec(columns=columns, exclude_columns=exclusions)

    result = SelectionCheck.from_spec(spec).evaluate(
        build_runtime_context(con, "target_view")
    )

    assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
    assert result.metrics["columns"] == expected


def test_plugin_rejects_invalid_column_selection(con) -> None:
    _seed_contract_view(con)
    spec = make_plugin_spec(columns=("   ",))

    result = _StubCheck.from_spec(spec).evaluate(build_runtime_context(con))

    assert_check_outcome(
        result, status=CheckStatus.ERROR, reason_code=ReasonCode.CONFIGURATION_INVALID
    )
    assert result.metrics["failed_stage"] == "pre_check"


# ============================================================================
# Phase 1 — Execution Correctness
# ============================================================================


def test_post_check_non_result_return_becomes_engine_error(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Returning a non-CheckResult from post_check() yields ERROR / ENGINE_ERROR."""
    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    check = _StubCheck(
        "bad_post",
        Severity.CRITICAL,
        post_fn=lambda _ctx, _res: "not_a_result",
    )

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.ENGINE_ERROR,
    )

    failed_stage = result.metrics["failed_stage"]
    assert isinstance(failed_stage, str)
    assert "post_check" in failed_stage


@pytest.mark.parametrize(
    "bad_output",
    [
        pytest.param(("only", "three", "items"), id="wrong_tuple_length"),
        pytest.param(("PASSED", None, "msg", {}), id="non_enum_status"),
        pytest.param(
            (CheckStatus.PASSED, "BAD_REASON", "msg", {}),
            id="non_enum_reason_code",
        ),
        pytest.param(
            (CheckStatus.PASSED, None, 123, {}),
            id="non_str_message",
        ),
        pytest.param(
            (CheckStatus.PASSED, None, "msg", ["not_a_mapping"]),
            id="invalid_metrics_type",
        ),
    ],
)
def test_run_check_invalid_return_shapes_become_engine_error(
    con: duckdb.DuckDBPyConnection,
    bad_output: Any,
) -> None:
    """Malformed run_check() return tuples or field types yield ERROR / ENGINE_ERROR."""
    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    check = _StubCheck(
        "bad_run",
        Severity.CRITICAL,
        run_fn=lambda _ctx: bad_output,
    )

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.ENGINE_ERROR,
    )
    assert result.metrics["failed_stage"] == "run_check"


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_reason"),
    [
        pytest.param(
            CheckValidationError("missing prerequisite"),
            CheckStatus.FAILED,
            ReasonCode.COLUMN_MISSING,
            id="check_validation_error_is_failed",
        ),
        pytest.param(
            KeyError("missing_col"),
            CheckStatus.FAILED,
            ReasonCode.COLUMN_MISSING,
            id="key_error_is_failed",
        ),
        pytest.param(
            ValueError("bad threshold"),
            CheckStatus.ERROR,
            ReasonCode.CONFIGURATION_INVALID,
            id="value_error_is_configuration_error",
        ),
        pytest.param(
            RuntimeError("column mentioned in runtime boom"),
            CheckStatus.ERROR,
            ReasonCode.DATASET_NOT_FOUND,
            id="runtime_error_with_column_word_is_not_structural",
        ),
    ],
)
def test_pre_check_exception_classification_uses_types_not_substrings(
    con: duckdb.DuckDBPyConnection,
    exc: Exception,
    expected_status: CheckStatus,
    expected_reason: ReasonCode,
) -> None:
    """pre_check() classifies failures by exception type rather than message substrings."""
    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    def raise_exc(_ctx: QualityGateExecutionContext) -> None:
        raise exc

    check = _StubCheck(
        "pre_check_cls",
        Severity.CRITICAL,
        pre_fn=raise_exc,
    )

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=expected_status,
        reason_code=expected_reason,
    )
    assert result.metrics["failed_stage"] == "pre_check"


def test_from_spec_rejects_unexpected_runtime_deps() -> None:
    """from_spec() rejects unexpected keyword arguments via _validate_runtime_deps."""
    spec = make_plugin_spec()

    with pytest.raises(TypeError, match="unexpected runtime_deps"):
        _StubCheck.from_spec(spec, rogue_dep="unexpected")


def test_from_spec_rejects_non_plugin_spec() -> None:
    """Default from_spec() rejects CheckSpec implementations other than PluginCheckSpec."""
    non_plugin_spec: CheckSpec = CsvDatasetSpec(
        name="not_a_check_spec",
        path=Path("x.csv"),
        header=True,
    )  # type: ignore[assignment]

    with pytest.raises(TypeError, match="PluginCheckSpec"):
        _StubCheck.from_spec(non_plugin_spec)


@pytest.mark.parametrize("reserved_key", ["name", "severity"])
def test_from_spec_rejects_reserved_plugin_params(
    reserved_key: str,
) -> None:
    """Plugin params cannot override core check identity fields."""
    spec = make_plugin_spec(
        params={reserved_key: "malicious_override"},
    )

    with pytest.raises(ValueError, match="reserved keys"):
        _StubCheck.from_spec(spec)


# ============================================================================
# Phase 2 — Data Integrity
# ============================================================================


def test_run_check_none_metrics_normalized_to_empty_dict(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """None metrics returned by run_check() are normalized to an empty mapping."""
    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    check = _StubCheck(
        "none_metrics",
        Severity.WARNING,
        run_fn=lambda _ctx: (
            CheckStatus.PASSED,
            None,
            "ok",
            None,
        ),
    )

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.PASSED,
        reason_code=None,
    )
    assert isinstance(result.metrics, dict)
    assert "rows_checked" not in result.metrics
    stage_timings = result.metrics["stage_timings_ms"]
    assert isinstance(stage_timings, dict)
    assert set(stage_timings.keys()) == {
        "pre_check",
        "run_check",
        "post_check",
    }


def test_metrics_ownership_precedence_and_reserved_key_isolation(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """post_check overrides run_check metrics while reserved keys stay isolated."""
    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    def enrich(
        _ctx: QualityGateExecutionContext,
        res: CheckResult,
    ) -> CheckResult:
        updated_metrics = dict(res.metrics)
        updated_metrics["rows_checked"] = 10
        updated_metrics["enriched_flag"] = True
        updated_metrics["stage_timings_ms"] = {"tampered": 0}

        return res.model_copy(update={"metrics": updated_metrics})

    check = _StubCheck(
        "metrics_check",
        Severity.INFO,
        post_fn=enrich,
    )

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.PASSED,
        reason_code=None,
    )
    assert result.metrics["rows_checked"] == 10
    assert result.metrics["enriched_flag"] is True
    assert "error_message" not in result.metrics

    stage_timings = result.metrics["stage_timings_ms"]
    assert isinstance(stage_timings, dict)
    assert set(stage_timings.keys()) == {
        "pre_check",
        "run_check",
        "post_check",
    }


def test_post_check_preserves_diagnostics_and_isolates_reserved_metrics(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Post-check enrichment preserves diagnostics but cannot replace engine timings."""
    assert DIAGNOSTIC_KEYS, "Expected telemetry diagnostic keys to be defined."

    diagnostic_key = next(iter(DIAGNOSTIC_KEYS))

    _seed_contract_view(con)
    ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"])

    def enrich(
        _ctx: QualityGateExecutionContext,
        res: CheckResult,
    ) -> CheckResult:
        updated_metrics = dict(res.metrics)
        updated_metrics[diagnostic_key] = "preserved_diagnostic"
        updated_metrics["rows_checked"] = 10
        updated_metrics["stage_timings_ms"] = {"tampered": 0}

        return res.model_copy(update={"metrics": updated_metrics})

    check = _StubCheck(
        "diagnostic_preservation",
        Severity.WARNING,
        post_fn=enrich,
    )

    result = check.evaluate(ctx)

    assert result.metrics[diagnostic_key] == "preserved_diagnostic"
    assert result.metrics["rows_checked"] == 10

    stage_timings = result.metrics["stage_timings_ms"]
    assert isinstance(stage_timings, dict)
    assert set(stage_timings.keys()) == {
        "pre_check",
        "run_check",
        "post_check",
    }


# ============================================================================
# Phase 3 — Test Double Integration
# ============================================================================


def test_mock_connection_context_works_with_check_contract() -> None:
    """MockConnection integrates cleanly with build_runtime_context and BaseCheck.evaluate."""
    mock_con = MockConnection(result=(1,))
    ctx = build_runtime_context(
        mock_con,
        "target_view",
        dialect="duckdb",
    )

    check = _StubCheck("mock_check", Severity.WARNING)

    result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.PASSED,
        reason_code=None,
    )
    assert not math.isnan(result.duration_ms)
