"""Unit tests for numeric baseline drift evaluation and lifecycle contracts.

Verifies:
    - Relative drift calculation, threshold boundaries, and symmetric change detection.
    - Null-state transitions and zero-baseline drift behavior.
    - Handling of negative baseline means, sign changes, and zero thresholds.
    - Default check configuration, column normalization, and identifier validation.
    - Construction from declarative drift specifications and runtime dependency validation.
    - Pre-check validation of thresholds, configured columns,
      baseline statistics, and dataset schema.
    - Validation precedence between configuration errors and missing-column failures.
    - Baseline mean availability, numeric type enforcement, and partial baseline coverage.
    - DuckDB-backed row counts, observed means, and per-column drift evaluation.
    - Drift metrics, event generation, baseline version propagation, and configured column ordering.
    - Skipped-column reporting for missing, invalid, null, or unavailable
      baseline and runtime statistics.
    - Relative drift handling for zero and negative means, including inclusive threshold boundaries.
    - SQL execution order, identifier quoting, and metric key naming conventions.
    - Defensive handling of malformed driver results, invalid statistics, and database exceptions.
    - Lifecycle outcome classification, failed-stage telemetry, and reserved metric isolation.
    - JSON serialization round-trips, severity-based blocking behavior, and exit-code derivation.
    - End-to-end drift detection against DuckDB views and CSV-backed datasets.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name,protected-access
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic import TypeAdapter

from datapulse.checks import numeric_drift as numeric_drift_module
from datapulse.checks.numeric_drift import NumericBaselineDriftCheck
from datapulse.context.runtime_execution_context import QualityGateExecutionContext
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

# Row-count / stats statements run_check is expected to emit (whitespace-normalised).
_ROW_COUNT_SQL = 'SELECT COUNT(*) FROM "target_view"'
_ROW_COUNT_ERROR = "Unable to retrieve runtime dataset row count."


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
        environment="DEV",
        catalog="LOCAL",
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


class _Cursor:
    def __init__(self, row: Any) -> None:
        self._row = row

    def fetchone(self) -> Any:
        return self._row


class _ScriptedConnection:
    """Replays queued `fetchone()` rows, or raises queued exceptions, one per execute().

    Real engines cannot be coaxed into returning a bool row count or a 1-tuple stats
    row, but run_check defends against both; a scripted driver reaches those branches.
    """

    def __init__(self, *script: Any) -> None:
        self._script = list(script)
        self.statements: list[str] = []

    def execute(self, sql: str) -> _Cursor:
        self.statements.append(" ".join(sql.split()))
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _Cursor(item)


def _scripted_ctx(
    *script: Any,
) -> tuple[QualityGateExecutionContext, _ScriptedConnection]:
    """Build a production execution context around a scripted connection."""
    con = _ScriptedConnection(*script)
    ctx = build_runtime_context(
        con,
        view_name="target_view",
        dialect="duckdb",
    )
    return ctx, con


def _stats_sql(column: str) -> str:
    return (
        f'SELECT AVG("{column}") AS observed_mean, '
        f'COUNT("{column}") AS observation_count FROM "target_view"'
    )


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
    def test_both_means_none_is_not_drift(self):
        assert NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=None, observed_mean=None, threshold=0.15
        ) == (None, False, None)

    @pytest.mark.parametrize(
        ("baseline", "observed"),
        [
            pytest.param(None, 5.0, id="baseline-null"),
            pytest.param(5.0, None, id="observed-null"),
            pytest.param(0.0, None, id="zero-baseline-observed-null"),
            pytest.param(None, 0.0, id="baseline-null-observed-zero"),
        ],
    )
    def test_exactly_one_null_mean_is_a_null_state_transition(self, baseline, observed):
        assert NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=baseline, observed_mean=observed, threshold=0.15
        ) == (None, True, "null_state_transition")

    @pytest.mark.parametrize("observed", [0.0, -0.0])
    def test_zero_baseline_with_zero_observed_passes_with_no_relative_drift(
        self, observed
    ):
        # Relative drift is undefined against a zero denominator, so it is None (not 0.0).
        assert NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=0.0, observed_mean=observed, threshold=0.15
        ) == (None, False, None)

    @pytest.mark.parametrize("observed", [0.001, -5.0, 42.0])
    def test_zero_baseline_with_nonzero_observed_drifts_with_no_relative_drift(
        self, observed
    ):
        assert NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=0.0, observed_mean=observed, threshold=0.15
        ) == (None, True, "zero_baseline_transition")

    def test_zero_baseline_transition_ignores_threshold(self):
        assert NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=0.0, observed_mean=0.001, threshold=1e9
        ) == (None, True, "zero_baseline_transition")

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

    def test_relative_drift_below_threshold_does_not_drift(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0,
            observed_mean=114.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.14)
        assert (drifted, reason) == (False, None)

    def test_drift_is_symmetric_for_decreases(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0,
            observed_mean=80.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.20)
        assert (drifted, reason) == (True, "relative_threshold_exceeded")

    def test_negative_baseline_uses_abs_denominator(self):
        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=-50.0,
            observed_mean=-60.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(0.20)
        assert (drifted, reason) == (True, "relative_threshold_exceeded")

    def test_sign_flip_is_measured_across_zero(self):
        rel, drifted, _ = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=-50.0,
            observed_mean=50.0,
            threshold=0.15,
        )
        assert rel == pytest.approx(2.0)
        assert drifted is True

    def test_zero_threshold_tolerates_identical_means_only(self):
        same = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0, observed_mean=100.0, threshold=0.0
        )
        assert same == (0.0, False, None)

        rel, drifted, reason = NumericBaselineDriftCheck._calculate_drift(
            baseline_mean=100.0, observed_mean=100.0001, threshold=0.0
        )
        assert rel == pytest.approx(1e-6)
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

    def test_none_columns_become_empty_list(self):
        assert NumericBaselineDriftCheck(columns=None).columns == []

    def test_name_and_severity_passthrough(self, severity):
        check = NumericBaselineDriftCheck(name="custom_drift", severity=severity)
        assert (check.name, check.severity) == ("custom_drift", severity)

    def test_baseline_and_threshold_are_stored_as_given(self):
        base = _build_baseline()
        check = NumericBaselineDriftCheck(schema_baseline=base, threshold=0.5)
        assert check.schema_baseline is base
        assert check.threshold == 0.5

    def test_column_names_are_stripped_after_validation(self, monkeypatch):
        # Validator is neutralised so this isolates the `.strip()` in __init__
        # from whatever whitespace policy validate_sql_identifier enforces.
        monkeypatch.setattr(
            numeric_drift_module, "validate_sql_identifier", lambda _name: None
        )
        check = NumericBaselineDriftCheck(columns=["  score ", "latency"])
        assert check.columns == ["score", "latency"]

    def test_each_column_is_validated_at_construction(self, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(
            numeric_drift_module, "validate_sql_identifier", seen.append
        )
        NumericBaselineDriftCheck(columns=["a", "b"])
        assert seen == ["a", "b"]

    @pytest.mark.parametrize("bad_name", ["bad col", 'x"; DROP TABLE t; --', "1score"])
    def test_malformed_column_fails_fast_at_construction(self, bad_name):
        with pytest.raises(CheckConfigurationError):
            NumericBaselineDriftCheck(columns=["score", bad_name])

    def test_threshold_and_baseline_are_not_validated_until_pre_check(self):
        # Construction must stay cheap & side-effect free; bad config surfaces in pre_check.
        check = NumericBaselineDriftCheck(
            columns=["score"], schema_baseline=None, threshold=-1.0
        )
        assert check.threshold == -1.0
        assert check.schema_baseline is None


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

    def test_spec_type_is_checked_before_runtime_deps(self):
        plugin = PluginCheckSpec(type="custom", name="p")
        with pytest.raises(TypeError, match="expects DriftCheckSpec"):
            NumericBaselineDriftCheck.from_spec(plugin)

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

    def test_unexpected_runtime_deps_are_rejected_before_missing_baseline(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            NumericBaselineDriftCheck.from_spec(self._spec(), extra_dep=123)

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
        assert check.threshold == 0.1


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

    @pytest.mark.parametrize("bad_threshold", ["0.15", None, [0.15], True, False])
    def test_rejects_non_numeric_threshold(self, con, make_check, bad_threshold):
        # bool is an int subclass, so True/False must be rejected explicitly.
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(
            CheckConfigurationError, match="threshold must be a finite number"
        ):
            make_check(threshold=bad_threshold).pre_check(ctx)  # type: ignore[arg-type]

    @pytest.mark.parametrize("threshold", [0, 0.0, 1, 0.15, 10.0])
    def test_accepts_int_and_float_thresholds_including_zero(
        self, con, make_check, threshold
    ):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        assert make_check(threshold=threshold).pre_check(ctx) is None

    @pytest.mark.parametrize("empty_cols", [[], (), None])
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

    def test_threshold_is_validated_before_columns_and_baseline(self, con):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        check = NumericBaselineDriftCheck(
            columns=[], schema_baseline=None, threshold=-1.0
        )
        with pytest.raises(CheckConfigurationError, match="threshold"):
            check.pre_check(ctx)

    def test_columns_are_validated_before_baseline(self, con):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        check = NumericBaselineDriftCheck(columns=[], schema_baseline=None)
        with pytest.raises(CheckConfigurationError, match="At least one column"):
            check.pre_check(ctx)

    def test_rejects_baseline_with_no_usable_mean_for_any_configured_column(
        self, con, make_check
    ):
        create_view(con, "SELECT 1.0 AS score, 2.0 AS latency")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "score": ("DOUBLE", {}),
                "latency": ("DOUBLE", {"median": 2.0}),
            }
        )
        with pytest.raises(
            CheckConfigurationError,
            match="No configured columns have available baseline mean statistics",
        ):
            make_check(columns=["score", "latency"], schema_baseline=base).pre_check(
                ctx
            )

    def test_rejects_when_configured_columns_are_absent_from_baseline(
        self, con, make_check
    ):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"other": ("DOUBLE", {"mean": 1.0})})
        with pytest.raises(CheckConfigurationError, match="No configured columns"):
            make_check(columns=["score"], schema_baseline=base).pre_check(ctx)

    @pytest.mark.parametrize(
        "bad_mean", ["not_a_number", float("nan"), float("inf"), True, [1.0], None]
    )
    def test_rejects_unusable_baseline_mean_values(self, con, make_check, bad_mean):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        raw_base = _RawBaseline(
            version=1, columns=[_RawColumn(name="score", stats={"mean": bad_mean})]
        )
        with pytest.raises(CheckConfigurationError, match="No configured columns"):
            make_check(columns=["score"], schema_baseline=raw_base).pre_check(ctx)

    def test_one_usable_baseline_mean_is_enough_for_pre_check_to_pass(
        self, con, make_check
    ):
        # Partial coverage is allowed: run_check reports the rest as skipped.
        create_view(con, "SELECT 1.0 AS known_col, 2.0 AS unprofiled_col")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "known_col": ("DOUBLE", {"mean": 1.0}),
                "unprofiled_col": ("DOUBLE", {}),
            }
        )
        check = make_check(
            columns=["known_col", "unprofiled_col"], schema_baseline=base
        )
        assert check.pre_check(ctx) is None

    def test_baseline_means_are_only_required_for_configured_columns(
        self, con, make_check
    ):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "score": ("DOUBLE", {"mean": 1.0}),
                "unrelated": ("DOUBLE", {}),
            }
        )
        assert (
            make_check(columns=["score"], schema_baseline=base).pre_check(ctx) is None
        )

    def test_missing_column_takes_precedence_over_baseline_problems(
        self, con, make_check
    ):
        # Dataset-structure failures (COLUMN_MISSING) must not be masked by a
        # baseline-configuration failure.
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {})})
        with pytest.raises(CheckValidationError, match="COLUMN_MISSING"):
            make_check(columns=["ghost"], schema_baseline=base).pre_check(ctx)

    def test_baseline_check_is_independent_of_dataset_contents(self, con, make_check):
        # No rows needed: pre_check reads baseline stats, never the data.
        create_view(con, "SELECT NULL::DOUBLE AS score WHERE false")
        ctx = duckdb_ctx(con)
        assert make_check(columns=["score"]).pre_check(ctx) is None

    def test_missing_column_raises_validation_error(self, con, make_check):
        create_view(con, "SELECT 1.0 AS score")
        ctx = duckdb_ctx(con)
        with pytest.raises(CheckValidationError) as exc:
            make_check(columns=["score", "missing_col"]).pre_check(ctx)
        assert (
            str(exc.value)
            == "COLUMN_MISSING: Column 'missing_col' does not exist in dataset view "
            "'target_view'. Available columns: ['score']."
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
        quoted = bad_name.replace('"', '""')
        create_view(con, f'SELECT 1.0 AS score, 2.0 AS "{quoted}"')
        ctx = duckdb_ctx(con)
        # Construction validates too, so the with-block must cover make_check().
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
#   run_check (DuckDB-backed)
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
        assert message == (
            "Numeric drift remained within threshold (0.15) across 1 evaluated column(s)."
        )
        assert metrics["baseline_version"] == 42
        assert metrics["evaluated_columns"] == ['"score"']
        assert metrics["evaluated_column_count"] == 1
        assert metrics["drifted_columns"] == {}
        assert metrics["drifted_column_count"] == 0
        assert metrics["columns_without_baseline"] == []
        assert metrics["skipped_column_count"] == 0
        assert metrics["total_row_count"] == 2
        assert metrics["drift_events"] == []

        col_m = metrics["evaluated_column_metrics"]['"score"']
        assert col_m["expected_mean"] == 100.0
        assert col_m["observed_mean"] == pytest.approx(110.0)
        assert col_m["relative_drift"] == pytest.approx(0.10)
        assert col_m["is_drifted"] is False
        assert col_m["drift_reason"] is None
        assert col_m["threshold"] == 0.15
        assert col_m["observation_count"] == 2
        assert col_m["total_row_count"] == 2

    def test_fails_when_threshold_exceeded_and_emits_drift_events(
        self, con, make_check
    ):
        create_view(con, "SELECT * FROM (VALUES (150.0), (150.0)) AS t(score)")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            version=3,
            columns_spec={"score": ("DOUBLE", {"mean": 100.0})},
        )

        status, reason, message, metrics = make_check(
            columns=["score"],
            schema_baseline=base,
            threshold=0.15,
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_DETECTED)
        assert message == "Detected statistical drift in 1 of 1 evaluated column(s)."
        assert metrics["drifted_column_count"] == 1
        # Per-column dicts are keyed by the quoted identifier, not the raw name.
        assert list(metrics["drifted_columns"]) == ['"score"']
        drifted = metrics["drifted_columns"]['"score"']
        assert drifted["drift_reason"] == "relative_threshold_exceeded"
        assert drifted["relative_drift"] == pytest.approx(0.5)
        assert drifted["is_drifted"] is True
        assert drifted is metrics["evaluated_column_metrics"]['"score"']
        # Events carry the raw column name for downstream consumers.
        assert metrics["drift_events"] == [
            {
                "column_name": "score",
                "metric": "mean",
                "observed": pytest.approx(150.0),
                "threshold": 0.15,
                "baseline_version": 3,
            }
        ]

    def test_decrease_beyond_threshold_also_fails(self, con, make_check):
        create_view(con, "SELECT 50.0 AS score")
        ctx = duckdb_ctx(con)

        status, reason, _, metrics = make_check(columns=["score"]).run_check(ctx)

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_DETECTED)
        assert metrics["drifted_columns"]['"score"']["relative_drift"] == pytest.approx(
            0.5
        )

    def test_drift_exactly_at_threshold_passes(self, con, make_check):
        create_view(con, "SELECT 115.0 AS score")
        ctx = duckdb_ctx(con)

        status, reason, _, metrics = make_check(
            columns=["score"], threshold=0.15
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["drifted_column_count"] == 0

    def test_zero_threshold_fails_on_any_deviation(self, con, make_check):
        create_view(con, "SELECT 100.5 AS score")
        ctx = duckdb_ctx(con)

        status, reason, _, _ = make_check(columns=["score"], threshold=0.0).run_check(
            ctx
        )

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_DETECTED)

    def test_int_threshold_is_normalised_to_float_in_metrics(self, con, make_check):
        create_view(con, "SELECT 150.0 AS score")
        ctx = duckdb_ctx(con)

        status, _, _, metrics = make_check(columns=["score"], threshold=1).run_check(
            ctx
        )

        assert status is CheckStatus.PASSED
        threshold = metrics["evaluated_column_metrics"]['"score"']["threshold"]
        assert threshold == 1.0 and isinstance(threshold, float)

    def test_integer_baseline_mean_is_accepted_and_coerced_to_float(
        self, con, make_check
    ):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        raw_base = _RawBaseline(
            version=1, columns=[_RawColumn(name="score", stats={"mean": 100})]
        )

        _, _, _, metrics = make_check(
            columns=["score"], schema_baseline=raw_base
        ).run_check(ctx)

        expected = metrics["evaluated_column_metrics"]['"score"']["expected_mean"]
        assert expected == 100.0 and isinstance(expected, float)

    def test_zero_baseline_and_zero_observed_passes_with_null_relative_drift(
        self, con, make_check
    ):
        create_view(con, "SELECT * FROM (VALUES (-1.0), (1.0)) AS t(score)")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": 0.0})})

        status, reason, _, metrics = make_check(
            columns=["score"], schema_baseline=base
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.PASSED, None)
        col_m = metrics["evaluated_column_metrics"]['"score"']
        assert col_m["observed_mean"] == pytest.approx(0.0)
        assert col_m["relative_drift"] is None
        assert col_m["is_drifted"] is False
        assert col_m["drift_reason"] is None

    def test_zero_baseline_with_nonzero_observed_fails_regardless_of_threshold(
        self, con, make_check
    ):
        create_view(con, "SELECT 0.001 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": 0.0})})

        status, reason, _, metrics = make_check(
            columns=["score"], schema_baseline=base, threshold=1000.0
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_DETECTED)
        drifted = metrics["drifted_columns"]['"score"']
        assert drifted["drift_reason"] == "zero_baseline_transition"
        assert drifted["relative_drift"] is None
        assert metrics["drift_events"][0]["observed"] == pytest.approx(0.001)

    def test_negative_baseline_mean_is_evaluated_with_abs_denominator(
        self, con, make_check
    ):
        create_view(con, "SELECT -60.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": -50.0})})

        status, _, _, metrics = make_check(
            columns=["score"], schema_baseline=base, threshold=0.15
        ).run_check(ctx)

        assert status is CheckStatus.FAILED
        assert metrics["drifted_columns"]['"score"']["relative_drift"] == pytest.approx(
            0.20
        )

    def test_integer_column_mean_is_evaluated(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES (90), (110)) AS t(score)")
        ctx = duckdb_ctx(con)

        status, _, _, metrics = make_check(columns=["score"]).run_check(ctx)

        assert status is CheckStatus.PASSED
        col_m = metrics["evaluated_column_metrics"]['"score"']
        assert col_m["observed_mean"] == pytest.approx(100.0)
        assert col_m["relative_drift"] == pytest.approx(0.0)

    def test_multiple_columns_report_only_the_drifted_ones(self, con, make_check):
        create_view(con, "SELECT 100.0 AS stable, 200.0 AS shifted")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            version=9,
            columns_spec={
                "stable": ("DOUBLE", {"mean": 100.0}),
                "shifted": ("DOUBLE", {"mean": 100.0}),
            },
        )

        status, reason, message, metrics = make_check(
            columns=["stable", "shifted"], schema_baseline=base
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DRIFT_DETECTED)
        assert message == "Detected statistical drift in 1 of 2 evaluated column(s)."
        assert metrics["evaluated_columns"] == ['"stable"', '"shifted"']
        assert metrics["evaluated_column_count"] == 2
        assert list(metrics["drifted_columns"]) == ['"shifted"']
        assert metrics["drifted_column_count"] == 1
        assert [e["column_name"] for e in metrics["drift_events"]] == ["shifted"]
        assert metrics["drift_events"][0]["baseline_version"] == 9
        assert metrics["evaluated_column_metrics"]['"stable"']["is_drifted"] is False

    def test_columns_are_evaluated_in_configured_order(self, con, make_check):
        create_view(con, "SELECT 1.0 AS a, 1.0 AS b")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "a": ("DOUBLE", {"mean": 1.0}),
                "b": ("DOUBLE", {"mean": 1.0}),
            }
        )

        _, _, _, metrics = make_check(
            columns=["b", "a"], schema_baseline=base
        ).run_check(ctx)

        assert metrics["evaluated_columns"] == ['"b"', '"a"']

    def test_missing_baseline_mean_makes_evaluation_incomplete(self, con, make_check):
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

        assert (status, reason) == (CheckStatus.ERROR, ReasonCode.ENGINE_ERROR)
        assert metrics["evaluated_columns"] == ['"known_col"']
        assert metrics["evaluated_column_count"] == 1
        # Skipped columns are listed by raw name, not quoted.
        assert metrics["columns_without_baseline"] == ["unprofiled_col"]
        assert metrics["skipped_column_count"] == 1

    def test_missing_baseline_column_makes_evaluation_incomplete(self, con, make_check):
        create_view(con, "SELECT 100.0 AS known_col, 5.0 AS brand_new_col")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"known_col": ("DOUBLE", {"mean": 100.0})})

        status, _, _, metrics = make_check(
            columns=["known_col", "brand_new_col"], schema_baseline=base
        ).run_check(ctx)

        assert status is CheckStatus.ERROR
        assert metrics["columns_without_baseline"] == ["brand_new_col"]
        assert metrics["evaluated_columns"] == ['"known_col"']

    def test_incomplete_evaluation_preserves_drift_findings(self, con, make_check):
        create_view(con, "SELECT 500.0 AS known_col, 1.0 AS unprofiled_col")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "known_col": ("DOUBLE", {"mean": 100.0}),
                "unprofiled_col": ("DOUBLE", {}),
            }
        )

        status, reason, message, metrics = make_check(
            columns=["known_col", "unprofiled_col"], schema_baseline=base
        ).run_check(ctx)

        assert (status, reason) == (CheckStatus.ERROR, ReasonCode.ENGINE_ERROR)
        assert "unprofiled_col" in message
        assert metrics["columns_without_baseline"] == ["unprofiled_col"]
        assert metrics["skipped_column_count"] == 1
        assert metrics["drifted_column_count"] == 1
        assert metrics["drift_events"][0]["column_name"] == "known_col"

    def test_unavailable_baseline_and_runtime_means_are_reported(self, con, make_check):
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

        assert (status, reason) == (CheckStatus.ERROR, ReasonCode.ENGINE_ERROR)
        assert metrics["evaluated_columns"] == ['"known_col"']
        assert metrics["evaluated_column_count"] == 1
        assert metrics["columns_without_baseline"] == ["null_base_col", "all_null_col"]
        assert metrics["skipped_column_count"] == 2
        assert metrics["unevaluated_columns"] == {
            "null_base_col": "baseline_mean_unavailable",
            "all_null_col": "runtime_mean_unavailable",
        }

    @pytest.mark.parametrize("non_finite", ["'inf'", "'-inf'", "'nan'"])
    def test_non_finite_observed_mean_makes_evaluation_incomplete(
        self, con, make_check, non_finite
    ):
        create_view(con, f"SELECT {non_finite}::DOUBLE AS bad, 1.0 AS good")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "bad": ("DOUBLE", {"mean": 1.0}),
                "good": ("DOUBLE", {"mean": 1.0}),
            }
        )

        status, _, _, metrics = make_check(
            columns=["bad", "good"], schema_baseline=base
        ).run_check(ctx)

        assert status is CheckStatus.ERROR
        assert metrics["evaluated_columns"] == ['"good"']
        assert metrics["columns_without_baseline"] == ["bad"]
        assert metrics["unevaluated_columns"] == {"bad": "runtime_mean_not_finite"}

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
        "bad_mean", ["not_a_number", float("nan"), float("inf"), True, [1.0]]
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

    def test_all_null_runtime_column_with_valid_baseline_raises_execution_error(
        self, con, make_check
    ):
        # Baseline is fine here; it is the runtime column that has zero observations.
        create_view(
            con, "SELECT * FROM (VALUES (NULL::DOUBLE), (NULL::DOUBLE)) AS t(score)"
        )
        ctx = duckdb_ctx(con)

        # Baseline was validated up front, so this is a runtime/data condition.
        with pytest.raises(
            CheckExecutionError, match="No configured columns have observable runtime"
        ):
            make_check(columns=["score"]).run_check(ctx)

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
        col_m = metrics["evaluated_column_metrics"]['"score"']
        assert col_m["observed_mean"] == pytest.approx(100.0)
        assert col_m["observation_count"] == 2
        assert col_m["total_row_count"] == 3

    def test_unsupported_column_type_surfaces_as_execution_error(self, con, make_check):
        # AVG() is not defined for LIST columns; the engine error must be wrapped.
        create_view(con, "SELECT [1, 2] AS score")
        ctx = duckdb_ctx(con)

        with pytest.raises(CheckExecutionError) as exc:
            make_check(columns=["score"]).run_check(ctx)

        assert str(exc.value) == (
            "Failed to retrieve runtime statistics for column 'score'."
        )
        assert exc.value.__cause__ is not None


# ============================================================================
#   run_check defensive branches (scripted driver)
# ============================================================================
class TestRunCheckDriverContract:
    """Branches guarding against a misbehaving driver/engine adapter."""

    @staticmethod
    def _check(**kw: Any) -> NumericBaselineDriftCheck:
        return NumericBaselineDriftCheck(
            columns=["score"], schema_baseline=_build_baseline(), **kw
        )

    def test_missing_baseline_is_rejected_before_any_sql_runs(self):
        ctx, con = _scripted_ctx()
        check = self._check()
        check.schema_baseline = None

        with pytest.raises(CheckConfigurationError, match="schema_baseline"):
            check.run_check(ctx)

        assert con.statements == []

    def test_no_usable_baseline_means_fails_before_any_sql_runs(self):
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {})})
        ctx, con = _scripted_ctx()
        check = NumericBaselineDriftCheck(columns=["score"], schema_baseline=base)

        with pytest.raises(CheckConfigurationError, match="No configured columns"):
            check.run_check(ctx)

        assert con.statements == []

    def test_happy_path_issues_one_count_then_one_stats_query_per_column(self):
        ctx, con = _scripted_ctx((10,), (100.0, 10))

        status, _, _, _ = self._check().run_check(ctx)

        assert status is CheckStatus.PASSED
        assert con.statements == [_ROW_COUNT_SQL, _stats_sql("score")]

    def test_column_without_baseline_mean_is_skipped_before_querying_it(self):
        base = _build_baseline(
            columns_spec={
                "known": ("DOUBLE", {"mean": 100.0}),
                "unprofiled": ("DOUBLE", {}),
            }
        )
        ctx, con = _scripted_ctx((4,), (100.0, 4))
        check = NumericBaselineDriftCheck(
            columns=["unprofiled", "known"], schema_baseline=base
        )

        _, _, _, metrics = check.run_check(ctx)

        # No stats round-trip is wasted on the unprofiled column.
        assert con.statements == [_ROW_COUNT_SQL, _stats_sql("known")]
        assert metrics["columns_without_baseline"] == ["unprofiled"]
        assert metrics["evaluated_columns"] == ['"known"']

    @pytest.mark.parametrize(
        "row",
        [
            pytest.param(None, id="no-row"),
            pytest.param((), id="empty-row"),
            pytest.param(("5",), id="string-count"),
            pytest.param((5.0,), id="float-count"),
            pytest.param((True,), id="bool-count"),
        ],
    )
    def test_malformed_row_count_result_is_rejected(self, row):
        ctx, _ = _scripted_ctx(row)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == _ROW_COUNT_ERROR

    def test_row_count_driver_exception_is_wrapped_with_cause(self):
        boom = RuntimeError("connection reset")
        ctx, _ = _scripted_ctx(boom)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == _ROW_COUNT_ERROR
        assert exc.value.__cause__ is boom

    def test_row_count_execution_error_is_reraised_unwrapped(self):
        original = CheckExecutionError("adapter said no")
        ctx, _ = _scripted_ctx(original)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert exc.value is original

    def test_zero_row_count_raises_before_any_stats_query(self):
        ctx, con = _scripted_ctx((0,))

        with pytest.raises(CheckExecutionError, match="contains no rows"):
            self._check().run_check(ctx)

        assert con.statements == [_ROW_COUNT_SQL]

    @pytest.mark.parametrize(
        "row",
        [
            pytest.param(None, id="no-row"),
            pytest.param((), id="empty-row"),
            pytest.param((100.0,), id="missing-count"),
        ],
    )
    def test_malformed_stats_row_is_rejected(self, row):
        ctx, _ = _scripted_ctx((5,), row)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == (
            "Unable to retrieve runtime statistics for column 'score'."
        )

    @pytest.mark.parametrize(
        "count",
        [
            pytest.param(True, id="bool"),
            pytest.param("2", id="string"),
            pytest.param(2.0, id="float"),
            pytest.param(None, id="none"),
        ],
    )
    def test_invalid_observation_count_is_rejected(self, count):
        ctx, _ = _scripted_ctx((5,), (100.0, count))

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == "Invalid observation count for column 'score'."

    @pytest.mark.parametrize(
        "observed",
        [
            pytest.param(True, id="bool"),
            pytest.param("100", id="string"),
            pytest.param([100.0], id="list"),
        ],
    )
    def test_invalid_observed_mean_type_is_rejected(self, observed):
        ctx, _ = _scripted_ctx((5,), (observed, 5))

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == "Invalid observed mean for column 'score'."

    @pytest.mark.parametrize(
        "row",
        [
            pytest.param((None, 0), id="null-mean-zero-count"),
            pytest.param((None, 3), id="null-mean-nonzero-count"),
            pytest.param((100.0, 0), id="mean-with-zero-count"),
        ],
    )
    def test_unobservable_column_is_skipped_not_failed(self, row):
        ctx, _ = _scripted_ctx((5,), row)

        # Nothing else evaluated, so the skip surfaces as an execution error.
        with pytest.raises(
            CheckExecutionError, match="No configured columns have observable runtime"
        ):
            self._check().run_check(ctx)

    def test_unobservable_column_is_listed_as_skipped_alongside_evaluated_ones(self):
        base = _build_baseline(
            columns_spec={
                "empty": ("DOUBLE", {"mean": 1.0}),
                "good": ("DOUBLE", {"mean": 100.0}),
            }
        )
        ctx, _ = _scripted_ctx((5,), (None, 0), (100.0, 5))
        check = NumericBaselineDriftCheck(
            columns=["empty", "good"], schema_baseline=base
        )

        _, _, _, metrics = check.run_check(ctx)

        assert metrics["columns_without_baseline"] == ["empty"]
        assert metrics["evaluated_columns"] == ['"good"']

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    def test_non_finite_observed_mean_is_skipped(self, value):
        ctx, _ = _scripted_ctx((5,), (value, 5))

        with pytest.raises(
            CheckExecutionError, match="No configured columns have observable runtime"
        ):
            self._check().run_check(ctx)

    def test_stats_driver_exception_is_wrapped_with_cause(self):
        boom = RuntimeError("binder error")
        ctx, _ = _scripted_ctx((5,), boom)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert str(exc.value) == (
            "Failed to retrieve runtime statistics for column 'score'."
        )
        assert exc.value.__cause__ is boom

    def test_stats_execution_error_is_reraised_unwrapped(self):
        original = CheckExecutionError("adapter said no")
        ctx, _ = _scripted_ctx((5,), original)

        with pytest.raises(CheckExecutionError) as exc:
            self._check().run_check(ctx)

        assert exc.value is original

    @pytest.mark.parametrize(
        "value", [100, Decimal("100.000000")], ids=["int", "decimal"]
    )
    def test_observed_exact_numeric_mean_is_coerced_to_float(self, value):
        ctx, _ = _scripted_ctx((2,), (value, 2))

        _, _, _, metrics = self._check().run_check(ctx)

        observed = metrics["evaluated_column_metrics"]['"score"']["observed_mean"]
        assert observed == 100.0 and isinstance(observed, float)

    def test_dialect_quote_char_is_applied_to_sql_and_metric_keys(self):
        ctx, con = _scripted_ctx((2,), (100.0, 2))

        _, _, _, metrics = self._check().run_check(ctx)

        assert 'AVG("score")' in con.statements[1]
        assert list(metrics["evaluated_column_metrics"]) == ['"score"']


# ============================================================================
#   evaluate() lifecycle, telemetry, and severity/exit behavior
# ============================================================================
class TestEvaluateOutcomes:
    def test_missing_columns_report_complete_schema(self, con, make_check):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)

        result = make_check(columns=["missing_a", "score", "missing_b"]).evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert result.metrics["error_details"]["available_columns"] == ["score"]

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
            reason_code=ReasonCode.DRIFT_DETECTED,
        )
        assert result.metrics["drifted_column_count"] == 1
        assert result.metrics["drift_events"][0]["column_name"] == "score"

    def test_unprofiled_required_column_makes_evaluation_incomplete(
        self, con, make_check
    ):
        create_view(con, "SELECT 100.0 AS known_col, 1.0 AS unprofiled_col")
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "known_col": ("DOUBLE", {"mean": 100.0}),
                "unprofiled_col": ("DOUBLE", {}),
            }
        )
        result = make_check(
            columns=["known_col", "unprofiled_col"], schema_baseline=base
        ).evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.ERROR, reason_code=ReasonCode.ENGINE_ERROR
        )
        assert result.metrics["columns_without_baseline"] == ["unprofiled_col"]
        assert result.metrics["skipped_column_count"] == 1
        assert result.metrics["unevaluated_columns"] == {
            "unprofiled_col": "baseline_mean_unavailable"
        }

    def test_all_null_required_column_identifies_incomplete_coverage(
        self, con, make_check
    ):
        create_view(con, "SELECT NULL::DOUBLE AS score")
        ctx = duckdb_ctx(con)

        result = make_check(columns=["score"]).evaluate(ctx)

        assert result.status is CheckStatus.ERROR
        assert result.metrics["error_details"]["unevaluated_columns"] == {
            "score": "runtime_mean_unavailable"
        }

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

    def test_missing_baseline_maps_to_error_configuration_invalid(
        self, con, make_check
    ):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        check = make_check(columns=["score"])
        check.schema_baseline = None
        result = check.evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_no_usable_baseline_stats_maps_to_error_configuration_invalid(
        self, con, make_check
    ):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {})})
        result = make_check(columns=["score"], schema_baseline=base).evaluate(ctx)

        # Baseline stats are validated in pre_check, so this is a true configuration
        # error and no SQL ever runs.
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"
        assert "No configured columns have available baseline mean" in result.message

    def test_missing_column_still_wins_over_unusable_baseline(self, con, make_check):
        create_view(con, "SELECT 100.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"ghost": ("DOUBLE", {})})
        result = make_check(columns=["ghost"], schema_baseline=base).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_all_null_runtime_column_maps_to_error_engine_error(self, con, make_check):
        create_view(
            con, "SELECT * FROM (VALUES (NULL::DOUBLE), (NULL::DOUBLE)) AS t(score)"
        )
        ctx = duckdb_ctx(con)
        result = make_check(columns=["score"]).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"
        assert "observable runtime values" in result.message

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

    def test_unsupported_column_type_maps_to_error_engine_error(self, con, make_check):
        create_view(con, "SELECT [1, 2] AS score")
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

    def test_failed_result_with_none_relative_drift_roundtrips_through_json(
        self, con, make_check
    ):
        # Zero-baseline drift carries relative_drift=None; it must survive serialisation.
        create_view(con, "SELECT 5.0 AS score")
        ctx = duckdb_ctx(con)
        base = _build_baseline(columns_spec={"score": ("DOUBLE", {"mean": 0.0})})
        result = make_check(columns=["score"], schema_baseline=base).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DRIFT_DETECTED,
        )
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
            reason_code=ReasonCode.DRIFT_DETECTED,
        )
        # Quoted-key / raw-name contract holds end to end, not just in unit stubs.
        assert list(bad_res.metrics["drifted_columns"]) == ['"confidence_score"']
        assert bad_res.metrics["drift_events"][0]["column_name"] == "confidence_score"

    def test_mixed_columns_end_to_end_flag_only_the_shifted_one(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES (100.0, 10), (100.0, 30), (100.0, 50)) AS t(stable, shifted)",
        )
        ctx = duckdb_ctx(con)
        base = _build_baseline(
            columns_spec={
                "stable": ("DOUBLE", {"mean": 100.0}),
                "shifted": ("DOUBLE", {"mean": 60.0}),
            }
        )

        result = make_check(
            columns=["stable", "shifted"], schema_baseline=base, threshold=0.15
        ).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DRIFT_DETECTED,
        )
        assert result.metrics["evaluated_column_count"] == 2
        assert list(result.metrics["drifted_columns"]) == ['"shifted"']
        assert result.metrics["drifted_columns"]['"shifted"'][
            "relative_drift"
        ] == pytest.approx(0.5)
