"""Test suite for numeric baseline drift evaluation (`NumericBaselineDriftCheck`).

Layers, cheapest first:
    1. Pure helper / drift policy    (_calculate_drift rules & edge cases)
    2. Construction / from_spec      (defaults, DriftCheckSpec, runtime_deps)
    3. pre_check                     (threshold, columns, baseline, schema check)
    4. run_check                     (row counts, baseline stats, SQL & drift math)
    5. evaluate()                    (lifecycle triage, metrics, JSON, severity/exit)
    6. Real DuckDB                   (end-to-end execution against DuckDB views/CSV)
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name,protected-access
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import TypeAdapter

from datapulse.checks.numeric_drift import NumericBaselineDriftCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline
from datapulse.spec.specifications import CheckSpec, DriftCheckSpec, PluginCheckSpec
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    assert_check_outcome,
    build_runtime_context,
    create_view,
    duckdb_ctx,
)


# ----------------------------------------------------------------------------
# Helpers & fixtures aligned with schema_baseline.py and runtime_execution_context.py
# ----------------------------------------------------------------------------
def _build_baseline(
    *,
    dataset_name: str = "test_dataset",
    version: int = 1,
    origin: BaselineOrigin = BaselineOrigin.EXPLICIT_UPDATE,
    columns_spec: dict[str, tuple[str, dict[str, float]]] | None = None,
    created_by: str = "test_suite",
) -> SchemaBaseline:
    """Construct a valid SchemaBaseline using real domain models."""
    raw_cols = (
        columns_spec
        if columns_spec is not None
        else {"score": ("DOUBLE", {"mean": 100.0})}
    )
    cols = tuple(
        ColumnSchema(name=col_name, dtype=dtype, stats=dict(stats))
        for col_name, (dtype, stats) in raw_cols.items()
    )
    return SchemaBaseline(
        dataset_name=dataset_name,
        version=version,
        origin=origin,
        columns=cols,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        created_by=created_by,
    )


@dataclass
class _RawColumn:
    name: str
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class _RawBaseline:
    """Stand-in solely for testing untyped/None stats rejected by ColumnSchema."""

    version: int = 1
    columns: list[_RawColumn] = field(default_factory=list)


@pytest.fixture
def make_check(severity):
    """Factory so each test states only what it cares about."""

    def _make(
        *,
        columns: list[str] | tuple[str, ...] | None = ("score",),
        schema_baseline: Any = None,
        threshold: float = 0.15,
        name: str = "numerical_drift_check",
        **kw: Any,
    ) -> NumericBaselineDriftCheck:
        kw.setdefault("severity", severity)
        baseline = _build_baseline() if schema_baseline is None else schema_baseline
        return NumericBaselineDriftCheck(
            name=name,
            columns=columns,
            schema_baseline=baseline,
            threshold=threshold,
            **kw,
        )

    return _make


# ============================================================================
#   Pure drift policy (_calculate_drift)
# ============================================================================
class TestCalculateDrift:
    def test_both_means_none_is_not_drifted(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=None,
            observed_mean=None,
            threshold=0.15,
        )
        assert (rel, drifted, reason) == (None, False, None)

    @pytest.mark.parametrize(
        ("baseline_mean", "observed_mean"),
        [
            (None, 10.0),
            (10.0, None),
            (None, 0.0),
            (0.0, None),
        ],
    )
    def test_null_state_transition_is_drifted(self, baseline_mean, observed_mean):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=baseline_mean,
            observed_mean=observed_mean,
            threshold=0.15,
        )
        assert (rel, drifted, reason) == (None, True, "null_state_transition")

    def test_zero_baseline_with_zero_observed_passes(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=0.0,
            observed_mean=0.0,
            threshold=0.15,
        )
        assert (rel, drifted, reason) == (0.0, False, None)

    @pytest.mark.parametrize("observed", [0.001, -5.0, 42.0])
    def test_zero_baseline_with_nonzero_observed_drifts(self, observed):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=0.0,
            observed_mean=observed,
            threshold=0.15,
        )
        assert (rel, drifted, reason) == (None, True, "zero_baseline_transition")

    def test_relative_drift_equal_to_threshold_does_not_drift(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0,
            observed_mean=115.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.15)
        assert (drifted, reason) == (False, None)

    def test_relative_drift_above_threshold_drifts(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0,
            observed_mean=116.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.16)
        assert (drifted, reason) == (True, "relative_threshold_exceeded")

    def test_negative_baseline_uses_abs_denominator(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=-50.0,
            observed_mean=-60.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.20)
        assert (drifted, reason) == (True, "relative_threshold_exceeded")


# ============================================================================
#   Construction & from_spec
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = NumericBaselineDriftCheck()
        assert check.name == "numerical_drift_check"
        assert check.severity == Severity.CRITICAL
        assert check.columns == []
        assert check.schema_baseline is None
        assert check.threshold == 0.15

    def test_copies_sequence_of_columns(self):
        src = ("a", "b")
        check = NumericBaselineDriftCheck(columns=src)
        assert check.columns == ["a", "b"]
        assert check.columns is not src

    def test_name_and_severity_passthrough(self, severity):
        check = NumericBaselineDriftCheck(name="custom_drift", severity=severity)
        assert (check.name, check.severity) == ("custom_drift", severity)


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> DriftCheckSpec:
        fields: dict[str, Any] = {
            "type": "drift",
            "name": "drift_check",
            "columns": ("score", "latency"),
            "threshold": 0.2,
        }
        fields.update(overrides)
        return DriftCheckSpec(**fields)

    def test_builds_check_from_spec_and_baseline(self):
        base = _build_baseline(version=3)
        check = NumericBaselineDriftCheck.from_spec(
            self._spec(),
            schema_baseline=base,
        )
        assert check.name == "drift_check"
        assert check.columns == ["score", "latency"]
        assert check.threshold == 0.2
        assert check.schema_baseline is base

    def test_explicit_severity_propagates(self):
        check = NumericBaselineDriftCheck.from_spec(
            self._spec(severity=Severity.WARNING),
            schema_baseline=_build_baseline(),
        )
        assert check.severity is Severity.WARNING

    def test_rejects_non_drift_spec(self):
        plugin = PluginCheckSpec(type="custom", name="p")
        with pytest.raises(
            TypeError, match="expects DriftCheckSpec, got PluginCheckSpec"
        ):
            NumericBaselineDriftCheck.from_spec(
                plugin, schema_baseline=_build_baseline()
            )

    def test_requires_schema_baseline_in_runtime_deps(self):
        with pytest.raises(ValueError, match="requires 'schema_baseline'"):
            NumericBaselineDriftCheck.from_spec(self._spec())

    def test_rejects_none_schema_baseline(self):
        with pytest.raises(ValueError, match="requires 'schema_baseline'"):
            NumericBaselineDriftCheck.from_spec(self._spec(), schema_baseline=None)

    def test_rejects_unexpected_runtime_deps(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            NumericBaselineDriftCheck.from_spec(
                self._spec(),
                schema_baseline=_build_baseline(),
                extra_dep=123,
            )

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "drift",
                "name": "d1",
                "columns": ["amount"],
                "threshold": 0.1,
            }
        )
        assert isinstance(spec, DriftCheckSpec)
        check = NumericBaselineDriftCheck.from_spec(
            spec, schema_baseline=_build_baseline()
        )
        assert check.columns == ["amount"]


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    def test_passes_when_valid_and_columns_exist(self, con, make_check):
        create_view(con, "SELECT 1.0 AS score, 2.0 AS latency")
        ctx = duckdb_ctx(con)
        assert make_check(columns=["score", "latency"]).pre_check(ctx) is None

    @pytest.mark.parametrize(
        "bad_threshold", [-0.01, float("inf"), float("-inf"), float("nan")]
    )
    def test_rejects_invalid_numeric_threshold(self, con, make_check, bad_threshold):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckConfigurationError, match="threshold"):
            make_check(threshold=bad_threshold).pre_check(ctx)

    @pytest.mark.parametrize("bad_threshold", ["0.15", None, [0.15], True])
    def test_rejects_non_numeric_threshold(self, con, make_check, bad_threshold):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(
            CheckConfigurationError, match="threshold must be a finite number"
        ):
            make_check(threshold=bad_threshold).pre_check(ctx)  # type: ignore[arg-type]

    def test_zero_threshold_is_allowed(self, con, make_check):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        assert make_check(threshold=0.0).pre_check(ctx) is None

    @pytest.mark.parametrize("empty_cols", [[], ()])
    def test_rejects_empty_columns(self, con, make_check, empty_cols):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckConfigurationError, match="At least one column"):
            make_check(columns=empty_cols).pre_check(ctx)

    def test_rejects_missing_schema_baseline(self, con, make_check):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        check = make_check(columns=["score"])
        check.schema_baseline = None
        with pytest.raises(
            CheckConfigurationError, match="schema_baseline must be provided"
        ):
            check.pre_check(ctx)

    def test_missing_column_raises_validation_error(self, con, make_check):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckValidationError) as exc:
            make_check(columns=["score", "missing_col"]).pre_check(ctx)
        assert (
            str(exc.value)
            == "COLUMN_MISSING: Column 'missing_col' does not exist in dataset view 'target_view'."
        )

    def test_unsafe_column_identifier_rejected(self, con, make_check):
        create_view(con, 'SELECT 1.0 AS score, 2.0 AS "bad""col"')
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckConfigurationError):
            make_check(columns=['bad"col']).pre_check(ctx)

    @pytest.mark.parametrize(
        "bad_name",
        [
            pytest.param("bad col", id="space"),
            pytest.param("first last name", id="multiple-spaces"),
            pytest.param("bad-col", id="hyphen"),
            pytest.param("a-b-c", id="multiple-hyphens"),
            pytest.param("col$", id="dollar"),
            pytest.param("col%", id="percent"),
            pytest.param("price(usd)", id="parentheses"),
            pytest.param("col.name", id="dot-reads-as-qualified-name"),
            pytest.param("col'name", id="single-quote"),
            pytest.param("col;", id="semicolon"),
            pytest.param('x"; DROP TABLE t; --', id="injection-attempt"),
            pytest.param("na\u00efve", id="non-ascii"),
            pytest.param("1score", id="leading-digit"),
        ],
    )
    def test_malformed_column_identifier_is_a_configuration_error(
        self, con, make_check, bad_name
    ):
        # The column really exists in the view, so rejection must come from naming
        # rules (CheckConfigurationError), not from a "column missing" lookup
        # (CheckValidationError).
        quoted = bad_name.replace('"', '""')
        create_view(con, f'SELECT 1.0 AS score, 2.0 AS "{quoted}"')
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckConfigurationError):
            make_check(columns=[bad_name]).pre_check(ctx)

    def test_one_malformed_name_among_valid_ones_rejects_the_whole_check(
        self, con, make_check
    ):
        create_view(con, 'SELECT 1.0 AS score, 2.0 AS "bad col"')
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckConfigurationError):
            make_check(columns=["score", "bad col"]).pre_check(ctx)

    @pytest.mark.parametrize(
        "good_name",
        [
            pytest.param("score", id="lowercase"),
            pytest.param("Score", id="mixed-case"),
            pytest.param("SCORE", id="uppercase"),
            pytest.param("_score", id="leading-underscore"),
            pytest.param("_", id="single-underscore"),
            pytest.param("score_2", id="underscore-and-digit"),
            pytest.param("score2", id="trailing-digit"),
            pytest.param("a_b_c_1", id="snake-case"),
        ],
    )
    def test_valid_column_identifier_is_accepted(self, con, make_check, good_name):
        create_view(con, f'SELECT 1.0 AS "{good_name}"')
        ctx = duckdb_ctx(con)
        baseline = _build_baseline(
            columns_spec={good_name: ("DOUBLE", {"mean": 1.0})},
        )
        check = make_check(columns=[good_name], schema_baseline=baseline)
        assert check.pre_check(ctx) is None


# ============================================================================
#   run_check
# ============================================================================
class TestRunCheck:
    def test_raises_configuration_error_when_baseline_missing(self, con, make_check):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        check = make_check(columns=["score"])
        check.schema_baseline = None
        with pytest.raises(CheckConfigurationError, match="schema_baseline"):
            check.run_check(ctx)

    def test_empty_dataset_raises_execution_error(self, con, make_check):
        create_view(con, "SELECT NULL::DOUBLE AS score WHERE false")
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckExecutionError, match="contains no rows"):
            make_check(columns=["score"]).run_check(ctx)

    def test_passes_within_threshold_and_populates_metrics(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES (105.0), (115.0)) AS t(score)")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            version=42,
            columns_spec={"score": ("DOUBLE", {"mean": 100.0})},
        )

        status, reason, message, metrics = make_check(
            columns=["score"],
            schema_baseline=base,
            threshold=0.15,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "0.15" in message and "1" in message
        assert metrics["baseline_version"] == 42
        assert metrics["evaluated_columns"] == ["score"]
        assert metrics["evaluated_column_count"] == 1
        assert metrics["drifted_columns"] == {}
        assert metrics["drifted_column_count"] == 0
        assert metrics["columns_without_baseline"] == []
        assert metrics["skipped_column_count"] == 0
        assert metrics["total_row_count"] == 2

        col_m = metrics["evaluated_column_metrics"]["score"]
        assert col_m["expected_mean"] == 100.0
        assert col_m["observed_mean"] == pytest.approx(110.0)
        assert col_m["relative_drift"] == pytest.approx(0.10)
        assert col_m["is_drifted"] is False
        assert col_m["drift_reason"] is None
        assert col_m["threshold"] == 0.15
        assert col_m["observation_count"] == 2
        assert col_m["total_row_count"] == 2

    def test_fails_when_threshold_exceeded(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES (150.0), (150.0)) AS t(score)")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": 100.0})})

        status, reason, message, metrics = make_check(
            columns=["score"],
            schema_baseline=base,
            threshold=0.15,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_EXCEEDED)
        assert "1 of 1" in message
        assert metrics["drifted_column_count"] == 1
        assert "score" in metrics["drifted_columns"]
        assert metrics["drifted_columns"]["score"]["drift_reason"] == (
            "relative_threshold_exceeded"
        )
        assert metrics["drifted_columns"]["score"]["relative_drift"] == pytest.approx(
            0.5
        )

    def test_skips_column_missing_mean_key_and_reports_skipped(self, con, make_check):
        create_view(con, "SELECT 100.0 AS known_col, 200.0 AS unprofiled_col")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "known_col": ("DOUBLE", {"mean": 100.0}),
                "unprofiled_col": ("DOUBLE", {}),
            }
        )

        status, reason, _, metrics = make_check(
            columns=["known_col", "unprofiled_col"],
            schema_baseline=base,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["evaluated_columns"] == ["known_col"]
        assert metrics["evaluated_column_count"] == 1
        assert metrics["columns_without_baseline"] == ["unprofiled_col"]
        assert metrics["skipped_column_count"] == 1

    def test_skips_null_baseline_and_all_null_runtime_when_other_column_evaluates(
        self, con, make_check
    ):
        create_view(
            con,
            "SELECT 100.0 AS known_col, 50.0 AS null_base_col, NULL::DOUBLE AS all_null_col",
        )
        ctx = duckdb_ctx(con)
        raw_base = _RawBaseline(
            version=1,
            columns=[
                _RawColumn(name="known_col", stats={"mean": 100.0}),
                _RawColumn(name="null_base_col", stats={"mean": None}),
                _RawColumn(name="all_null_col", stats={"mean": 25.0}),
            ],
        )

        status, reason, _, metrics = make_check(
            columns=["known_col", "null_base_col", "all_null_col"],
            schema_baseline=raw_base,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["evaluated_columns"] == ["known_col"]
        assert metrics["evaluated_column_count"] == 1
        assert metrics["columns_without_baseline"] == ["null_base_col", "all_null_col"]
        assert metrics["skipped_column_count"] == 2

    def test_raises_configuration_error_when_no_columns_have_baseline_mean(
        self, con, make_check
    ):
        create_view(con, "SELECT 10.0 AS a, 20.0 AS b")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "a": ("DOUBLE", {}),
                "b": ("DOUBLE", {}),
            }
        )

        with pytest.raises(
            CheckConfigurationError, match="No configured columns have available"
        ):
            make_check(columns=["a", "b"], schema_baseline=base).run_check(ctx)

    @pytest.mark.parametrize(
        "bad_mean", ["not_a_number", float("nan"), float("inf"), True]
    )
    def test_skips_invalid_baseline_mean_and_errors_when_none_remain(
        self, con, make_check, bad_mean
    ):
        create_view(con, "SELECT 10.0 AS score")
        ctx = duckdb_ctx(con)
        raw_base = _RawBaseline(
            version=1,
            columns=[_RawColumn(name="score", stats={"mean": bad_mean})],
        )

        with pytest.raises(
            CheckConfigurationError,
            match="No configured columns have available baseline mean statistics",
        ):
            make_check(columns=["score"], schema_baseline=raw_base).run_check(ctx)

    def test_skips_all_null_column_and_errors_when_none_remain(self, con, make_check):
        create_view(
            con, "SELECT * FROM (VALUES (NULL::DOUBLE), (NULL::DOUBLE)) AS t(score)"
        )
        ctx = duckdb_ctx(con)
        raw_base = _RawBaseline(
            version=1,
            columns=[_RawColumn(name="score", stats={"mean": None})],
        )

        with pytest.raises(
            CheckConfigurationError,
            match="No configured columns have available baseline mean statistics",
        ):
            make_check(columns=["score"], schema_baseline=raw_base).run_check(ctx)

    def test_partial_nulls_evaluate_using_available_numeric_values(
        self, con, make_check
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (100.0), (100.0), (NULL::DOUBLE)) AS t(score)",
        )
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": 100.0})})

        status, reason, _, metrics = make_check(
            columns=["score"],
            schema_baseline=base,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        col_m = metrics["evaluated_column_metrics"]["score"]
        assert col_m["observed_mean"] == pytest.approx(100.0)
        assert col_m["observation_count"] == 2
        assert col_m["total_row_count"] == 3


# ============================================================================
#   evaluate() lifecycle, telemetry, and severity/exit behavior
# ============================================================================
class TestEvaluateOutcomes:
    def test_pass_outcome(self, con, make_check, severity):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        result = make_check(columns=["score"]).evaluate(ctx)

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "numerical_drift_check"
        assert result.check_type == "NumericBaselineDriftCheck"
        assert result.severity is severity

    def test_fail_outcome_on_drift(self, con, make_check):
        create_view(con, "SELECT 500.0 AS score")
        ctx = duckdb_ctx(con)
        result = make_check(columns=["score"], threshold=0.15).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DRIFT_EXCEEDED,
        )
        assert result.metrics["drifted_column_count"] == 1

    def test_missing_column_maps_to_failed_column_missing(self, con, make_check):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        result = make_check(columns=["ghost"]).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_invalid_threshold_maps_to_error_configuration_invalid(
        self, con, make_check
    ):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        result = make_check(columns=["score"], threshold=-1.0).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_empty_dataset_maps_to_error_engine_error(self, con, make_check):
        create_view(con, "SELECT NULL::DOUBLE AS score WHERE false")
        ctx = duckdb_ctx(con)
        result = make_check(columns=["score"]).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con, make_check
    ):
        create_view(con, "SELECT * FROM (VALUES (100.0), (105.0)) AS t(score)")
        ctx = duckdb_ctx(con)
        check = make_check(columns=["score"])

        raw_metrics = check.run_check(ctx)[3]
        assert not set(raw_metrics) & RESERVED_METRIC_KEYS
        assert not set(raw_metrics) & DIAGNOSTIC_KEYS

        result = check.evaluate(ctx)
        assert set(result.metrics["stage_timings_ms"]) == {
            "pre_check",
            "run_check",
            "post_check",
        }
        assert CheckResult.model_validate_json(result.model_dump_json()) == result

    @pytest.mark.parametrize("sev", list(Severity))
    def test_drift_failure_blocks_only_when_critical(self, con, sev):
        create_view(con, "SELECT 500.0 AS score")
        ctx = duckdb_ctx(con)
        result = NumericBaselineDriftCheck(
            severity=sev,
            columns=["score"],
            schema_baseline=_build_baseline(
                columns_spec={"score": ("DOUBLE", {"mean": 100.0})}
            ),
            threshold=0.15,
        ).evaluate(ctx)

        blocking = sev is Severity.CRITICAL
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )


# ============================================================================
#   Real DuckDB integration
# ============================================================================
class TestAgainstRealDuckDB:
    def test_csv_fixture_confidence_score_drift_evaluation(
        self, con, sample_csv_path, make_check
    ):
        create_view(
            con,
            f"SELECT * FROM read_csv_auto('{sample_csv_path.as_posix()}')",
            view_name=DIALECT_VIEW_NAMES["duckdb"],
        )
        ctx = build_runtime_context(con, DIALECT_VIEW_NAMES["duckdb"], dialect="duckdb")

        base_ok = _build_baseline(
            columns_spec={"confidence_score": ("DOUBLE", {"mean": 0.90})}
        )
        ok_res = make_check(
            columns=["confidence_score"],
            schema_baseline=base_ok,
            threshold=0.10,
        ).evaluate(ctx)
        assert_check_outcome(ok_res, status=CheckStatus.PASSED, reason_code=None)

        base_drifted = _build_baseline(
            columns_spec={"confidence_score": ("DOUBLE", {"mean": 0.50})}
        )
        bad_res = make_check(
            columns=["confidence_score"],
            schema_baseline=base_drifted,
            threshold=0.10,
        ).evaluate(ctx)
        assert_check_outcome(
            bad_res,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DRIFT_EXCEEDED,
        )
