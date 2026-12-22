"""Unit tests for SQL not-null validation, aggregate execution, and quality gate lifecycle behavior.

Verifies:
    - Strict integer detection across Python and NumPy numeric types.
    - Rejection of booleans, floating-point values, and non-integer inputs.
    - Null-ratio threshold validation, finite-value enforcement, and boundary handling.
    - Column normalization, whitespace trimming, deduplication, and input validation.
    - Strict integer coercion and field-specific execution error reporting.
    - Single-row result extraction through DataFrame and fetchall cursor interfaces.
    - Cursor result validation, column mapping, positional fallback, and malformed result rejection.
    - Default check configuration, keyword-only arguments, and severity propagation.
    - Safe SQL identifier validation and check-name constraints.
    - Declarative specification conversion, discriminated parsing, and runtime dependency rejection.
    - Pre-check schema validation across DuckDB and Databricks dialects.
    - Dialect-specific relation quoting and schema inspection SQL generation.
    - Missing-column, malformed-relation, empty-relation, and driver-error handling.
    - Revalidation of mutated configuration before SQL execution.
    - Aggregate SQL generation, single-scan behavior, and duplicate-column normalization.
    - Null-ratio threshold comparisons, including exact boundaries and all-null columns.
    - Per-column failure metrics, null-count alignment, and zero-row handling.
    - Aggregate result validation and execution exception preservation.
    - Lifecycle mapping of validation, configuration, dataset, and engine errors.
    - Stage timing collection and termination at the failing lifecycle stage.
    - JSON round-trip compatibility and isolation of reserved telemetry metric keys.
    - Diagnostic redaction of secrets in rejected identifiers.
    - Severity-based blocking behavior and pipeline exit-code derivation.
    - End-to-end SQL execution against real DuckDB views and CSV-backed datasets.
    - Handling of empty relations, null values, quoted identifiers, and non-null sentinels.
    - Specification-to-check-to-result integration through the complete evaluation lifecycle.
    - Databricks Spark adapter execution through the DataFrame result interface.
    - Databricks-specific relation and column identifier quoting.
    - Regression coverage for large thresholds and strict integer type detection.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter

from datapulse.checks.not_null import (
    NotNullCheck,
    _coerce_strict_int,
    _extract_single_row,
    _is_strict_int,
    _normalize_columns,
    _validate_threshold,
)
from datapulse.context.runtime_execution_context import (
    DatabricksSparkAdapter,
    EngineDialect,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.spec.specifications import CheckSpec, NotNullCheckSpec, PluginCheckSpec
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    FakeSparkSession,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
)

DIALECTS = list(DIALECT_VIEW_NAMES)

# Representative (result tuple -> outcome) scenarios reused by several suites.
SCENARIOS: dict[str, dict[str, Any]] = {
    "pass": {"result": (10, 0)},
    "fail": {"result": (10, 5)},
    "zero_rows": {"result": (0, 0)},
}


# ----------------------------------------------------------------------------
# Local helpers / fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def make_check(severity):
    """Factory so each test states only what it cares about."""

    def _make(columns: Any = "id", max_null_ratio: float = 0.0, **kw: Any):
        kw.setdefault("severity", severity)
        return NotNullCheck(columns=columns, max_null_ratio=max_null_ratio, **kw)

    return _make


def _mock_ctx(
    *,
    result: tuple[Any, ...] | None = None,
    columns: tuple[str, ...] = ("id",),
    dialect: EngineDialect = "duckdb",
    view_name: str | None = None,
    **conn_kwargs: Any,
):
    """Context over a MockConnection whose DESCRIBE reports `columns`."""
    conn = MockConnection(
        result=result,
        describe_rows=[(c,) for c in columns],
        **conn_kwargs,
    )
    ctx = build_runtime_context(
        conn, view_name or DIALECT_VIEW_NAMES[dialect], dialect=dialect
    )
    return ctx, conn


class _DfCursor:
    def __init__(self, df: Any) -> None:
        self._df = df

    def df(self) -> Any:
        return self._df


class _RowsCursor:
    def __init__(self, rows: Any, description: Any = None) -> None:
        self._rows = rows
        self.description = description

    def fetchall(self) -> Any:
        return self._rows


class _NoApiCursor:
    """Exposes neither .df() nor .fetchall()."""


# ============================================================================
#  Pure helpers
# ============================================================================
class TestIsStrictInt:
    """Test strict integer validation helper behavior."""

    @pytest.mark.parametrize("value", [0, 1, -5, 10**12])
    def test_accepts_python_ints(self, value):
        assert _is_strict_int(value) is True

    @pytest.mark.parametrize("value", [True, False])
    def test_rejects_bools(self, value):
        # bool subclasses int; a True row count would silently pass as 1
        assert _is_strict_int(value) is False

    @pytest.mark.parametrize("value", [1.0, 0.5, "1", None, [1], b"1"])
    def test_rejects_non_integers(self, value):
        assert _is_strict_int(value) is False

    @pytest.mark.parametrize("value", [np.int64(3), np.uint8(3), np.int32(0)])
    def test_accepts_numpy_integers(self, value):
        assert _is_strict_int(value) is True

    @pytest.mark.parametrize("value", [np.float64(3.0), np.bool_(True)])
    def test_rejects_numpy_float_and_bool(self, value):
        assert _is_strict_int(value) is False


class TestValidateThreshold:
    @pytest.mark.parametrize("raw", [0, 1, 0.0, 1.0, 0.25, 0.999])
    def test_valid_values_return_float(self, raw):
        out = _validate_threshold(raw)
        assert isinstance(out, float) and out == float(raw)

    @pytest.mark.parametrize(
        "raw",
        [True, False, "0.5", None, [0.5], float("nan"), float("inf"), float("-inf")],
    )
    def test_non_numeric_or_non_finite(self, raw):
        with pytest.raises(CheckConfigurationError, match="finite numeric"):
            _validate_threshold(raw)

    @pytest.mark.parametrize("raw", [-0.0001, -1, 1.0001, 2])
    def test_out_of_range(self, raw):
        with pytest.raises(
            CheckConfigurationError, match=r"^max_null_ratio must be between"
        ):
            _validate_threshold(raw)


class TestNormalizeColumns:
    def test_single_string(self):
        assert _normalize_columns("id") == ("id",)

    def test_strips_whitespace(self):
        assert _normalize_columns(["  a ", "b\t"]) == ("a", "b")

    def test_deduplicates_preserving_first_seen_order(self):
        assert _normalize_columns(["b", "a", "b", "c", "a"]) == ("b", "a", "c")

    def test_dedup_happens_after_strip(self):
        assert _normalize_columns(["a", " a "]) == ("a",)

    def test_accepts_tuple(self):
        assert _normalize_columns(("a", "b")) == ("a", "b")

    def test_is_idempotent(self):
        once = _normalize_columns(["a", "b"])
        assert _normalize_columns(once) == once

    @pytest.mark.parametrize("bad", [[], ()])
    def test_empty_sequence(self, bad):
        with pytest.raises(CheckConfigurationError, match="At least one column"):
            _normalize_columns(bad)

    @pytest.mark.parametrize("bad", ["", "   ", ["a", ""], ["a", "  "]])
    def test_blank_names(self, bad):
        with pytest.raises(CheckConfigurationError):
            _normalize_columns(bad)

    @pytest.mark.parametrize("bad", [["a", 1], [None], ["a", b"b"], [("a",)]])
    def test_non_string_element(self, bad):
        with pytest.raises(CheckConfigurationError, match="must be strings"):
            _normalize_columns(bad)

    @pytest.mark.parametrize(
        "bad", [None, 5, b"abc", bytearray(b"abc"), {"a"}, iter(["a"])]
    )
    def test_non_sequence_input(self, bad):
        # bytes IS a Sequence but is excluded; sets are unordered, iterators consumable
        with pytest.raises(
            CheckConfigurationError, match="column name string or a sequence"
        ):
            _normalize_columns(bad)


class TestCoerceStrictInt:
    def test_returns_plain_int(self):
        assert isinstance(_coerce_strict_int(np.int64(7), field_name="x"), int)

    @pytest.mark.parametrize("bad", [None, 1.5, 2.0, True, "5"])
    def test_rejects_and_names_field(self, bad):
        with pytest.raises(CheckExecutionError, match="'my_field'"):
            _coerce_strict_int(bad, field_name="my_field")


class TestExtractSingleRow:
    COLS = ["total_row_count", "null_count_1"]

    def test_none_cursor(self):
        with pytest.raises(CheckExecutionError, match="no result"):
            _extract_single_row(None, self.COLS)

    def test_cursor_without_any_supported_api(self):
        with pytest.raises(CheckExecutionError, match=r"\.df\(\) or \.fetchall\(\)"):
            _extract_single_row(_NoApiCursor(), self.COLS)

    # --- DataFrame path -----------------------------------------------------
    def test_df_happy_path_ignores_extra_columns(self):

        cur = _DfCursor(
            pd.DataFrame([{"total_row_count": 5, "null_count_1": 2, "z": 9}])
        )
        assert _extract_single_row(cur, self.COLS) == {
            "total_row_count": 5,
            "null_count_1": 2,
        }

    def test_df_none(self):
        with pytest.raises(CheckExecutionError, match="no result"):
            _extract_single_row(_DfCursor(None), self.COLS)

    def test_df_empty(self):

        with pytest.raises(CheckExecutionError, match="no result"):
            _extract_single_row(_DfCursor(pd.DataFrame(columns=self.COLS)), self.COLS)

    def test_df_multiple_rows(self):

        cur = _DfCursor(
            pd.DataFrame({"total_row_count": [1, 2], "null_count_1": [0, 0]})
        )
        with pytest.raises(CheckExecutionError, match="2 rows; expected exactly 1"):
            _extract_single_row(cur, self.COLS)

    def test_df_missing_columns(self):

        cur = _DfCursor(pd.DataFrame([{"total_row_count": 5}]))
        with pytest.raises(
            CheckExecutionError, match=r"missing expected columns: \['null_count_1'\]"
        ):
            _extract_single_row(cur, self.COLS)

    # --- fetchall path ------------------------------------------------------
    def test_rows_empty(self):
        with pytest.raises(CheckExecutionError, match="no result"):
            _extract_single_row(_RowsCursor([]), self.COLS)

    def test_rows_multiple(self):
        with pytest.raises(CheckExecutionError, match="3 rows; expected exactly 1"):
            _extract_single_row(_RowsCursor([(1, 0)] * 3), self.COLS)

    @pytest.mark.parametrize("bad_row", ["ab", b"ab", 42, None])
    def test_row_not_a_sequence_of_values(self, bad_row):
        with pytest.raises(CheckExecutionError, match="not a sequence"):
            _extract_single_row(_RowsCursor([bad_row]), self.COLS)

    @pytest.mark.parametrize("row", [(5, 2), [5, 2]])
    def test_positional_mapping_without_description(self, row):
        out = _extract_single_row(_RowsCursor([row]), self.COLS)
        assert out == {"total_row_count": 5, "null_count_1": 2}

    def test_positional_length_mismatch(self):
        with pytest.raises(CheckExecutionError, match="1 columns; expected 2"):
            _extract_single_row(_RowsCursor([(5,)]), self.COLS)

    def test_empty_description_falls_back_to_positional(self):
        out = _extract_single_row(_RowsCursor([(5, 2)], description=[]), self.COLS)
        assert out == {"total_row_count": 5, "null_count_1": 2}

    def test_description_maps_by_name_not_position(self):
        desc = [("null_count_1",), ("total_row_count",)]
        out = _extract_single_row(_RowsCursor([(2, 5)], description=desc), self.COLS)
        assert out == {"total_row_count": 5, "null_count_1": 2}

    def test_description_missing_columns(self):
        desc = [("total_row_count",), ("other",)]
        with pytest.raises(
            CheckExecutionError, match=r"missing expected columns: \['null_count_1'\]"
        ):
            _extract_single_row(_RowsCursor([(5, 2)], description=desc), self.COLS)


# ============================================================================
#  Construction & from_spec
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = NotNullCheck(columns="id")
        assert check.name == "not_null_aggregate_check"
        assert check.severity == Severity.CRITICAL
        assert check.max_null_ratio == 0.0
        assert check.columns == ("id",)

    def test_name_and_severity_passthrough(self, severity):
        check = NotNullCheck(name="custom", severity=severity, columns="id")
        assert (check.name, check.severity) == ("custom", severity)

    def test_columns_normalized_and_threshold_coerced(self, make_check):
        check = make_check(columns=[" a ", "b", "a"], max_null_ratio=1)
        assert check.columns == ("a", "b")
        assert check.max_null_ratio == 1.0 and isinstance(check.max_null_ratio, float)

    def test_columns_is_keyword_only(self):
        with pytest.raises(TypeError):
            NotNullCheck("n", Severity.CRITICAL, "id")  # type: ignore[call-arg, misc]  # pylint: disable=too-many-function-args,missing-kwoa

    def test_helper_errors_surface_at_construction(self, make_check):
        # One representative per helper; exhaustive cases live in the helper suites
        with pytest.raises(CheckConfigurationError):
            make_check(columns=[])
        with pytest.raises(CheckConfigurationError):
            make_check(max_null_ratio=1.5)

    @pytest.mark.parametrize(
        "payload",
        [
            'a"; DROP TABLE x; --',  # classic breakout attempt
            'a"b',  # embedded quote
            "a b",  # whitespace in identifier
            "1abc",  # leading digit
            "a-b",
            "a.b",  # would read as a qualified name
            "é",  # non-ASCII
            "a\x00b",  # null byte (C-string truncation)
        ],
    )
    def test_unsafe_identifiers_rejected_before_any_sql(self, make_check, payload):
        with pytest.raises(CheckConfigurationError):
            make_check(columns=payload)

    def test_surrounding_whitespace_is_stripped_not_rejected(self, make_check):
        assert make_check(columns=" a\n").columns == ("a",)

    @pytest.mark.parametrize("name", ["my check", "1abc", "a-b"])
    def test_check_name_must_be_a_valid_identifier_at_construction(
        self, make_check, name
    ):
        with pytest.raises(ValueError):
            make_check(name=name)


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> NotNullCheckSpec:
        fields: dict[str, Any] = {
            "type": "not_null",
            "name": "spec_check",
            "columns": ("a", "b"),
            "max_null_ratio": 0.1,
        }
        fields.update(overrides)
        return NotNullCheckSpec(**fields)

    def test_builds_check_from_real_spec(self):
        check = NotNullCheck.from_spec(self._spec())
        assert (check.name, check.columns, check.max_null_ratio) == (
            "spec_check",
            ("a", "b"),
            0.1,
        )

    def test_spec_default_severity_is_critical_and_propagates(self):
        # The spec's fail-loud default must survive the hand-off into the check
        assert NotNullCheck.from_spec(self._spec()).severity is Severity.CRITICAL

    def test_explicit_severity_propagates(self):
        check = NotNullCheck.from_spec(self._spec(severity=Severity.WARNING))
        assert check.severity is Severity.WARNING

    def test_plugin_spec_rejected(self):
        plugin = PluginCheckSpec(type="custom", name="p")
        with pytest.raises(
            TypeError, match="expects NotNullCheckSpec, got PluginCheckSpec"
        ):
            NotNullCheck.from_spec(plugin)

    def test_unexpected_runtime_deps_listed_sorted(self):
        with pytest.raises(TypeError, match=r"unexpected runtime_deps: \['x', 'y'\]"):
            NotNullCheck.from_spec(self._spec(), y=1, x=2)

    def test_spec_accepts_columns_the_check_rejects(self):
        # Characterization: `ColumnName = str` is unvalidated at parse time, so the
        # error surfaces at check construction (fail-late), not at spec parsing.
        spec = self._spec(columns=("has space",))
        with pytest.raises(CheckConfigurationError):
            NotNullCheck.from_spec(spec)

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {"type": "not_null", "name": "nn", "columns": ["id"]}
        )
        assert isinstance(spec, NotNullCheckSpec)
        assert NotNullCheck.from_spec(spec).columns == ("id",)


# ============================================================================
#  pre_check
# ============================================================================
class TestPreCheck:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_passes_when_all_columns_exist(self, make_check, dialect):
        ctx, _ = _mock_ctx(columns=("id", "name"), dialect=dialect)
        assert make_check(columns=["id", "name"]).pre_check(ctx) is None

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_missing_column_message_names_column_and_view(self, make_check, dialect):
        ctx, _ = _mock_ctx(columns=("id",), dialect=dialect)
        with pytest.raises(CheckValidationError) as exc:
            make_check(columns=["id", "ghost"]).pre_check(ctx)
        assert str(exc.value) == (
            "COLUMN_MISSING: Column 'ghost' does not exist in dataset view "
            f"'{DIALECT_VIEW_NAMES[dialect]}'. Available columns: ['id']."
        )

    def test_all_missing_columns_are_reported(self, make_check):
        ctx, _ = _mock_ctx(columns=("id",))
        with pytest.raises(CheckValidationError) as exc:
            make_check(columns=["g1", "g2"]).pre_check(ctx)
        assert exc.value.details["missing_columns"] == ["g1", "g2"]

    def test_column_match_is_case_sensitive(self, make_check):
        # Pinning current behavior: DESCRIBE returns declared case, so 'ID' != 'id'
        ctx, _ = _mock_ctx(columns=("id",))
        with pytest.raises(CheckValidationError):
            make_check(columns="ID").pre_check(ctx)

    def test_described_names_are_whitespace_stripped(self, make_check):
        ctx, _ = _mock_ctx(columns=("  id ",))
        make_check(columns="id").pre_check(ctx)

    def test_does_not_run_aggregate_query(self, make_check):
        ctx, conn = _mock_ctx(columns=("id",))
        make_check().pre_check(ctx)
        assert not any("COUNT(*)" in q for q in conn.executed_queries)

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_describes_the_dialect_quoted_relation(self, make_check, dialect):
        expected_relation = (
            "`catalog`.`schema`.`target_view`"
            if dialect == "databricks"
            else '"target_view"'
        )
        expected_query = (
            f"DESCRIBE {expected_relation}"
            if dialect == "databricks"
            else f"PRAGMA table_info({expected_relation});"
        )
        ctx, conn = _mock_ctx(dialect=dialect)
        assert ctx.format_relation() == expected_relation

        make_check().pre_check(ctx)

        assert conn.executed_queries[0] == expected_query

    def test_empty_relation_raises_execution_error(self, make_check):
        ctx, _ = _mock_ctx(columns=())
        with pytest.raises(CheckExecutionError, match="does not exist or is empty"):
            make_check().pre_check(ctx)

    def test_driver_failure_is_wrapped_with_cause(self, make_check):
        boom = RuntimeError("catalog down")
        ctx, _ = _mock_ctx(error=boom)
        with pytest.raises(
            CheckExecutionError, match="Failed to inspect schema"
        ) as exc:
            make_check().pre_check(ctx)
        assert exc.value.__cause__ is boom

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_malformed_relation_is_a_configuration_error(self, make_check, dialect):
        # 2-part names are invalid in both dialects
        ctx, _ = _mock_ctx(dialect=dialect, view_name="schema.view")
        with pytest.raises(CheckConfigurationError, match="Invalid view name"):
            make_check().pre_check(ctx)


@pytest.mark.parametrize("stage", ["pre_check", "run_check"])
@pytest.mark.parametrize(
    ("attr", "bad"),
    [
        ("max_null_ratio", 7),
        ("max_null_ratio", float("nan")),
        ("columns", ()),
        ("columns", ("bad name",)),
    ],
)
def test_stage_revalidates_mutated_config(make_check, stage, attr, bad):
    """Each stage re-validates, so post-construction mutation cannot reach SQL."""
    ctx, conn = _mock_ctx(result=(10, 0))
    check = make_check()
    setattr(check, attr, bad)
    with pytest.raises(CheckConfigurationError):
        getattr(check, stage)(ctx)
    assert not any("COUNT(*)" in q for q in conn.executed_queries)


# ============================================================================
#  run_check (MockConnection)
# ============================================================================
class TestRunCheckQueryShape:
    def test_exact_sql_duckdb(self, make_check):
        ctx, conn = _mock_ctx(result=(10, 0, 0), columns=("a", "b"))
        make_check(columns=["a", "b"]).run_check(ctx)
        assert conn.executed_queries[-1] == (
            "SELECT COUNT(*) AS total_row_count, "
            'COUNT(*) - COUNT("a") AS null_count_1, '
            'COUNT(*) - COUNT("b") AS null_count_2 '
            'FROM "target_view"'
        )

    @pytest.mark.parametrize(
        ("dialect", "relation"),
        [
            ("duckdb", '"target_view"'),
            ("databricks", "`catalog`.`schema`.`target_view`"),
        ],
    )
    def test_relation_quoting_follows_dialect(self, make_check, dialect, relation):
        ctx, conn = _mock_ctx(result=(10, 0), dialect=dialect)
        make_check().run_check(ctx)
        assert conn.executed_queries[-1].endswith(f" FROM {relation}")

    def test_single_scan_regardless_of_column_count(self, make_check):
        ctx, conn = _mock_ctx(result=(10, 0, 0, 0), columns=("a", "b", "c"))
        make_check(columns=["a", "b", "c"]).run_check(ctx)
        assert sum("total_row_count" in q for q in conn.executed_queries) == 1

    def test_duplicate_columns_produce_one_alias(self, make_check):
        ctx, conn = _mock_ctx(result=(10, 0), columns=("a",))
        make_check(columns=["a", "a", " a "]).run_check(ctx)
        assert "null_count_2" not in conn.executed_queries[-1]


class TestRunCheckThresholds:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_pass_when_no_nulls(self, make_check, dialect):
        ctx, _ = _mock_ctx(result=(10, 0), dialect=dialect)
        status, reason, message, metrics = make_check().run_check(ctx)
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "0.0" in message
        assert metrics == {
            "total_rows": 10,
            "evaluated_columns": ("id",),
            "max_null_ratio": 0.0,
        }

    def test_default_threshold_fails_on_single_null_in_a_million(self, make_check):
        ctx, _ = _mock_ctx(result=(1_000_000, 1))
        status, reason, _, metrics = make_check().run_check(ctx)
        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )
        assert metrics["failing_columns"]["id"]["null_count"] == 1

    def test_ratio_equal_to_threshold_passes(self, make_check):
        # Strict '>' comparison: 2/10 == 0.2 must pass
        ctx, _ = _mock_ctx(result=(10, 2))
        assert make_check(max_null_ratio=0.2).run_check(ctx)[0] is CheckStatus.PASSED

    def test_ratio_just_above_threshold_fails(self, make_check):
        ctx, _ = _mock_ctx(result=(1_000_000, 200_001))
        assert make_check(max_null_ratio=0.2).run_check(ctx)[0] is CheckStatus.FAILED

    def test_threshold_one_never_fails_even_if_all_null(self, make_check):
        ctx, _ = _mock_ctx(result=(5, 5))
        assert make_check(max_null_ratio=1.0).run_check(ctx)[0] is CheckStatus.PASSED

    def test_failure_metrics_contain_only_offending_columns(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 3, 0), columns=("a", "b"))
        status, reason, message, metrics = make_check(
            columns=["a", "b"], max_null_ratio=0.2
        ).run_check(ctx)

        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )
        assert "1 column(s)" in message and "0.2" in message
        assert metrics["total_rows"] == 10
        assert metrics["max_null_ratio"] == 0.2
        assert metrics["failing_columns_count"] == 1
        assert list(metrics["failing_columns"]) == ["a"]
        detail = metrics["failing_columns"]["a"]
        assert detail["null_count"] == 3
        assert detail["null_ratio"] == pytest.approx(0.3)
        assert detail["allowed_threshold"] == 0.2

    def test_every_column_failing_is_counted(self, make_check):
        ctx, _ = _mock_ctx(result=(4, 4, 2), columns=("a", "b"))
        _, _, message, metrics = make_check(columns=["a", "b"]).run_check(ctx)
        assert metrics["failing_columns_count"] == 2
        assert set(metrics["failing_columns"]) == {"a", "b"}
        assert "2 column(s)" in message

    def test_null_counts_align_with_columns_by_position(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 0, 5), columns=("a", "b"))
        _, _, _, metrics = make_check(columns=["a", "b"]).run_check(ctx)
        assert list(metrics["failing_columns"]) == ["b"]

    def test_zero_rows_passes_and_skips_ratio_math(self, make_check):
        ctx, _ = _mock_ctx(result=(0, 0))
        status, reason, message, metrics = make_check().run_check(ctx)
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "zero rows" in message
        assert metrics["total_rows"] == 0
        assert metrics["evaluated_columns"] == ("id",)

    def test_db_api_description_maps_by_name_end_to_end(self, make_check):
        # Row arrives reordered; only the cursor description makes it correct
        ctx, _ = _mock_ctx(
            rows=[(5, 10)],
            description=[("null_count_1",), ("total_row_count",)],
        )
        status, _, _, metrics = make_check(max_null_ratio=0.5).run_check(ctx)
        assert status is CheckStatus.PASSED  # 5/10 == 0.5
        assert metrics["total_rows"] == 10


class TestRunCheckAggregateValidation:
    """Only what run_check itself owns; raw-shape errors are covered by the helper suites."""

    @pytest.mark.parametrize(
        ("row", "match"),
        [
            ((-1, 0), "non-negative"),
            ((10, -1), "Invalid null count"),
            ((10, 11), "Invalid null count"),
            ((None, 0), "total_row_count"),  # wiring: coercion helper is invoked
        ],
    )
    def test_rejects_impossible_aggregates(self, make_check, row, match):
        ctx, _ = _mock_ctx(result=row)
        with pytest.raises(CheckExecutionError, match=match):
            make_check().run_check(ctx)

    def test_error_names_offending_column(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 0, 99), columns=("a", "b"))
        with pytest.raises(CheckExecutionError, match="column 'b'"):
            make_check(columns=["a", "b"]).run_check(ctx)

    def test_driver_exception_is_wrapped_with_cause(self, make_check):
        boom = RuntimeError("connection reset")
        ctx, _ = _mock_ctx(result=(10, 0), run_error=boom)
        with pytest.raises(CheckExecutionError, match="Failed to execute") as exc:
            make_check().run_check(ctx)
        assert exc.value.__cause__ is boom

    def test_check_execution_error_not_double_wrapped(self, make_check):
        original = CheckExecutionError("custom upstream failure")
        ctx, _ = _mock_ctx(result=(10, 0), run_error=original)
        with pytest.raises(CheckExecutionError) as exc:
            make_check().run_check(ctx)
        assert exc.value is original


# ============================================================================
#  evaluate(): the lifecycle triage (status / reason / telemetry)
# ============================================================================
class TestEvaluateOutcomes:
    def test_all_columns_mode_honors_exclusions(self, con):
        create_view(con, "SELECT 'present' AS included, NULL AS excluded")
        spec = NotNullCheckSpec(
            name="not_null_all",
            type="not_null",
            exclude_columns=("excluded",),
        )

        result = NotNullCheck.from_spec(spec).evaluate(build_runtime_context(con))

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["evaluated_columns"] == ["included"]

    def test_excludes_column_with_spaces_from_all_columns_mode(self, con):
        create_view(con, 'SELECT 1 AS included, NULL AS "Customer ID"')
        spec = NotNullCheckSpec(
            name="not_null_all",
            type="not_null",
            exclude_columns=("Customer ID",),
        )

        result = NotNullCheck.from_spec(spec).evaluate(build_runtime_context(con))

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["evaluated_columns"] == ["included"]

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_missing_columns_include_complete_schema_without_data_query(
        self, make_check, dialect
    ):
        ctx, conn = _mock_ctx(columns=("id", "name"), dialect=dialect)

        result = make_check(columns=("missing_a", "id", "missing_b")).evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["failed_stage"] == "pre_check"
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert result.metrics["error_details"]["available_columns"] == ["id", "name"]
        assert "missing_a" in result.message and "missing_b" in result.message
        assert "id" in result.message and "name" in result.message
        assert len(conn.executed_queries) == 1
        assert conn.executed_queries[0].startswith(("PRAGMA", "DESCRIBE"))

    def test_pass(self, make_check, severity):
        ctx, _ = _mock_ctx(result=(10, 0))
        result = make_check().evaluate(ctx)
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "not_null_aggregate_check"
        assert result.check_type == "NotNullCheck"
        assert result.severity is severity
        assert result.metrics["evaluated_columns"] == [
            "id"
        ]  # tuple coerced to JSON list

    def test_fail(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 5))
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )
        assert result.metrics["failing_columns"]["id"]["null_count"] == 5

    def test_zero_rows(self, make_check):
        ctx, _ = _mock_ctx(result=(0, 0))
        assert_check_outcome(
            make_check().evaluate(ctx), status=CheckStatus.PASSED, reason_code=None
        )

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_missing_column_is_failed_not_error(self, make_check, dialect):
        # Intended: a missing column is a data-contract failure (blocking when CRITICAL)
        ctx, _ = _mock_ctx(columns=("id",), dialect=dialect)
        result = make_check(columns="ghost").evaluate(ctx)
        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.message.startswith(
            "Prerequisite check failed: COLUMN_MISSING: Column 'ghost'"
        )
        assert result.metrics["failed_stage"] == "pre_check"
        assert result.metrics["exception_type"] == "CheckValidationError"

    def test_unreadable_catalog_maps_to_dataset_not_found(self, make_check):
        ctx, _ = _mock_ctx(error=RuntimeError("catalog down"))
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result, status=CheckStatus.ERROR, reason_code=ReasonCode.DATASET_NOT_FOUND
        )
        assert result.metrics["exception_type"] == "CheckExecutionError"

    def test_empty_relation_maps_to_dataset_not_found(self, make_check):
        ctx, _ = _mock_ctx(columns=())
        assert_check_outcome(
            make_check().evaluate(ctx),
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.DATASET_NOT_FOUND,
        )

    def test_malformed_relation_maps_to_configuration_invalid(self, make_check):
        ctx, _ = _mock_ctx(view_name="schema.view")
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_mutated_config_maps_to_configuration_invalid(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 0))
        check = make_check()
        check.max_null_ratio = 7  # type: ignore[assignment]
        result = check.evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.message.startswith("Invalid check configuration:")
        assert result.metrics["failed_stage"] == "pre_check"

    @pytest.mark.parametrize(
        "conn_kwargs",
        [
            {"run_error": RuntimeError("boom")},  # driver failure
            {"result": (10, 99)},  # impossible aggregate
            {"rows": [(10, 0), (10, 0)]},  # multi-row aggregate
        ],
        ids=["driver_error", "impossible_aggregate", "multi_row"],
    )
    def test_run_stage_faults_map_to_engine_error(self, make_check, conn_kwargs):
        ctx, _ = _mock_ctx(**conn_kwargs)
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result, status=CheckStatus.ERROR, reason_code=ReasonCode.ENGINE_ERROR
        )
        assert result.metrics["failed_stage"] == "run_check"
        assert result.message.startswith("Check execution failed")


class TestEvaluateTelemetry:
    def test_all_three_stage_timings_on_success(self, make_check):
        ctx, _ = _mock_ctx(result=(10, 0))
        timings = make_check().evaluate(ctx).metrics["stage_timings_ms"]
        assert set(timings) == {"pre_check", "run_check", "post_check"}

    def test_timings_stop_at_the_failing_stage(self, make_check):
        ctx, _ = _mock_ctx(columns=("id",))
        pre = make_check(columns="ghost").evaluate(ctx).metrics["stage_timings_ms"]
        assert set(pre) == {"pre_check"}

        ctx, _ = _mock_ctx(result=(10, 99))
        run = make_check().evaluate(ctx).metrics["stage_timings_ms"]
        assert set(run) == {"pre_check", "run_check"}

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_result_survives_json_round_trip(self, make_check, scenario):
        # Tuples / nested dicts / floats from run_check must normalize to valid JSON
        ctx, _ = _mock_ctx(**SCENARIOS[scenario])
        result = make_check().evaluate(ctx)
        assert CheckResult.model_validate_json(result.model_dump_json()) == result

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_check_metric_keys_never_collide_with_reserved_keys(
        self, make_check, scenario
    ):
        # A collision would be silently dropped by assemble_metrics
        ctx, _ = _mock_ctx(**SCENARIOS[scenario])
        metrics = make_check().run_check(ctx)[3]
        assert not set(metrics) & RESERVED_METRIC_KEYS
        assert not set(metrics) & DIAGNOSTIC_KEYS

    def test_secrets_in_rejected_identifiers_are_redacted_from_the_result(
        self, make_check
    ):
        # Reaches evaluate() only via post-construction mutation, but then the
        # identifier is echoed into an exception: it must not leak into the result.
        ctx, _ = _mock_ctx(result=(10, 0))
        check = make_check()
        check.columns = ("token=abc123",)
        result = check.evaluate(ctx)
        assert result.status is CheckStatus.ERROR
        assert "abc123" not in result.message
        assert "abc123" not in str(result.metrics)
        assert "[REDACTED]" in result.message


class TestEvaluateSeverityAndExitCodes:
    @pytest.mark.parametrize("sev", list(Severity))
    def test_failure_blocks_only_when_critical(self, sev):
        ctx, _ = _mock_ctx(result=(10, 5))
        result = NotNullCheck(severity=sev, columns="id").evaluate(ctx)
        blocking = sev is Severity.CRITICAL
        assert result.severity is sev
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )

    @pytest.mark.parametrize("sev", list(Severity))
    def test_missing_column_blocks_only_when_critical(self, sev):
        ctx, _ = _mock_ctx(columns=("id",))
        result = NotNullCheck(severity=sev, columns="ghost").evaluate(ctx)
        assert result.is_blocking is (sev is Severity.CRITICAL)

    @pytest.mark.parametrize("sev", list(Severity))
    def test_error_outranks_severity(self, sev):
        ctx, _ = _mock_ctx(result=(10, 99))
        result = NotNullCheck(severity=sev, columns="id").evaluate(ctx)
        assert result.status is CheckStatus.ERROR
        assert derive_exit_code([result]) is ExitCode.RUN_ERROR


# ============================================================================
#  Real DuckDB
# ============================================================================
@pytest.fixture
def csv_ctx(con, sample_csv_path):
    """3 rows; patient_code has exactly 1 NULL (ratio 1/3)."""
    create_view(con, f"SELECT * FROM read_csv_auto('{sample_csv_path.as_posix()}')")
    return build_runtime_context(con, "target_view")


class TestAgainstRealDuckDB:
    def test_pre_check_passes_on_real_columns(self, make_check, csv_ctx):
        make_check(columns=["batch_id", "patient_code"]).pre_check(csv_ctx)

    def test_complete_columns_pass_at_zero_threshold(self, make_check, csv_ctx):
        status, reason, *_ = make_check(
            columns=["batch_id", "confidence_score"]
        ).run_check(csv_ctx)
        assert (status, reason) == (CheckStatus.PASSED, None)

    def test_null_column_fails_at_zero_threshold(self, make_check, csv_ctx):
        status, reason, _, metrics = make_check(columns="patient_code").run_check(
            csv_ctx
        )
        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )
        assert metrics["total_rows"] == 3
        assert metrics["failing_columns"]["patient_code"]["null_count"] == 1

    def test_exact_boundary_ratio_passes(self, make_check, csv_ctx):
        # 1/3 computed in the check == 1/3 as threshold -> '>' is False
        check = make_check(columns="patient_code", max_null_ratio=1 / 3)
        assert check.run_check(csv_ctx)[0] is CheckStatus.PASSED

    def test_threshold_just_below_ratio_fails(self, make_check, csv_ctx):
        check = make_check(columns="patient_code", max_null_ratio=0.33)
        assert check.run_check(csv_ctx)[0] is CheckStatus.FAILED

    def test_mixed_columns_only_flag_the_null_one(self, make_check, csv_ctx):
        _, _, _, metrics = make_check(
            columns=["batch_id", "patient_code", "confidence_score"]
        ).run_check(csv_ctx)
        assert list(metrics["failing_columns"]) == ["patient_code"]

    def test_empty_relation_passes(self, con, make_check):
        create_view(
            con, "SELECT NULL::INTEGER AS id, NULL::VARCHAR AS name WHERE false"
        )
        ctx = build_runtime_context(engine=con, view_name="target_view")
        status, _, message, metrics = make_check(columns=["id", "name"]).run_check(ctx)
        assert status is CheckStatus.PASSED
        assert metrics["total_rows"] == 0 and "zero rows" in message

    def test_all_null_column(self, con, make_check):
        create_view(con, "SELECT NULL::INTEGER AS x FROM range(4)")
        ctx = build_runtime_context(con, "target_view")
        _, _, _, metrics = make_check(columns="x").run_check(ctx)
        assert metrics["failing_columns"]["x"]["null_ratio"] == pytest.approx(1.0)

    def test_keyword_and_mixed_case_columns_are_quoted_correctly(self, con, make_check):
        create_view(con, 'SELECT 1 AS "order", NULL::INTEGER AS "Group"')
        ctx = build_runtime_context(con, "target_view")
        check = make_check(columns=["order", "Group"])
        check.pre_check(ctx)
        _, _, _, metrics = check.run_check(ctx)
        assert list(metrics["failing_columns"]) == ["Group"]

    @pytest.mark.parametrize("value_sql", ["''", "' '", "'NaN'::DOUBLE", "0", "false"])
    def test_non_null_sentinels_count_as_present(self, con, make_check, value_sql):
        # Completeness means NOT NULL only: empty strings, NaN, zero are real values
        create_view(con, f"SELECT {value_sql} AS x")
        ctx = build_runtime_context(con, "target_view")
        assert make_check(columns="x").run_check(ctx)[0] is CheckStatus.PASSED

    def test_evaluate_pass_and_fail(self, make_check, csv_ctx):
        ok = make_check(columns="batch_id").evaluate(csv_ctx)
        assert_check_outcome(ok, status=CheckStatus.PASSED, reason_code=None)
        bad = make_check(columns="patient_code").evaluate(csv_ctx)
        assert_check_outcome(
            bad,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

    def test_evaluate_missing_column(self, make_check, csv_ctx):
        assert_check_outcome(
            make_check(columns="nope").evaluate(csv_ctx),
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_evaluate_nonexistent_view(self, con, make_check):
        ctx = build_runtime_context(con, "no_such_view")
        assert_check_outcome(
            make_check().evaluate(ctx),
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.DATASET_NOT_FOUND,
        )

    def test_spec_dict_to_result_end_to_end(self, con):
        create_view(con, "SELECT * FROM (VALUES (1, 'a'), (2, NULL)) t(id, name)")
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "not_null",
                "name": "nn",
                "columns": ["id", "name"],
                "max_null_ratio": 0.5,
            }
        )
        result = NotNullCheck.from_spec(spec).evaluate(
            build_runtime_context(con, "target_view")
        )
        assert_check_outcome(
            result, status=CheckStatus.PASSED, reason_code=None
        )  # 0.5 !> 0.5
        assert result.check_name == "nn"


# ============================================================================
#  Databricks path (DatabricksSparkAdapter -> .df()), no cluster required
# ============================================================================
class TestDatabricksSparkAdapterPath:
    @staticmethod
    def _ctx(nulls: int, total: int = 10):
        spark = FakeSparkSession(
            describe_rows=[("id", "int", None)],
            aggregate={"total_row_count": total, "null_count_1": nulls},
        )
        ctx = build_runtime_context(
            DatabricksSparkAdapter(spark),
            DIALECT_VIEW_NAMES["databricks"],
            dialect="databricks",
        )
        return ctx, spark

    @pytest.mark.parametrize(
        ("nulls", "status", "reason"),
        [
            (0, CheckStatus.PASSED, None),
            (3, CheckStatus.FAILED, ReasonCode.NULL_THRESHOLD_EXCEEDED),
        ],
    )
    def test_outcomes_via_spark_proxy(self, make_check, nulls, status, reason):
        ctx, _ = self._ctx(nulls)
        assert_check_outcome(
            make_check().evaluate(ctx), status=status, reason_code=reason
        )

    def test_queries_use_backtick_relation(self, make_check):
        ctx, spark = self._ctx(0)
        make_check().evaluate(ctx)
        assert spark.executed_queries[0] == "DESCRIBE `catalog`.`schema`.`target_view`"
        assert spark.executed_queries[1].endswith(
            " FROM `catalog`.`schema`.`target_view`"
        )


# ============================================================================
#    REGRESSION TESTS: Previously identified defects that have been resolved.
#    These tests ensure the corresponding behavior does not regress.
# ============================================================================
class TestRegressionCases:
    def test_databricks_column_identifiers_use_backticks(self, make_check):
        ctx, conn = _mock_ctx(result=(10, 0), columns=("a",), dialect="databricks")
        make_check(columns="a").run_check(ctx)
        assert "COUNT(`a`)" in conn.executed_queries[-1]

    def test_huge_int_threshold_is_a_configuration_error(self):
        with pytest.raises(CheckConfigurationError):
            _validate_threshold(10**400)

    def test_integer_detection_is_not_fooled_by_type_names(self):
        class interval_like:  # noqa: N801 - deliberately named to trip the heuristic  # pylint: disable=invalid-name,too-few-public-methods
            pass

        assert _is_strict_int(interval_like()) is False
