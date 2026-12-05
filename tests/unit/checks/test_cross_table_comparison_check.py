"""Unit tests for cross-table comparison checks, parity evaluation, and lifecycle contracts.

Verifies:
    - Domain value normalization, including null handling, whitespace stripping, and case folding.
    - Best-match selection, similarity scoring, tie-breaking, and iterable candidate support.
    - Dialect-specific identifier quoting for DuckDB and Databricks.
    - Default check configuration and constructor field normalization.
    - Construction from declarative specifications and runtime dependency validation.
    - Specification type enforcement and optional schema baseline attachment.
    - Pre-check validation of relation names, join keys, comparison columns, and numeric configuration bounds.
    - Inclusive threshold boundaries and rejection of invalid numeric types and values.
    - Baseline relation availability and target/baseline column validation.
    - Dialect-specific SQL quoting during baseline schema inspection.
    - Parity evaluation, mismatch calculations, and inclusive mismatch thresholds.
    - Unrounded threshold comparisons and rounded mismatch reporting.
    - Inner join behavior, composite join keys, and duplicate baseline key fan-out.
    - String-based value comparison and case-sensitive SQL parity semantics.
    - Row-level mismatch counting and per-column mismatch breakdowns.
    - Initial-run and baselined null, blank, and empty-value handling.
    - Configurable blank-to-null equivalence and null-transition detection.
    - Baseline version and target environment metric propagation.
    - Fuzzy matching diagnostics, similarity tolerance, and normalized suggestion keys.
    - Optional mismatch samples, sample limits, and diagnostic query execution conditions.
    - Diagnostic query limits and exception handling for aggregate and sample queries.
    - Configuration revalidation during check execution.
    - Lifecycle outcome classification for passing, failing, configuration, validation, and engine errors.
    - Failed-stage telemetry, reserved metric isolation, stage timings, and JSON round-trip compatibility.
    - Severity-based blocking behavior and pipeline exit-code derivation.
    - Databricks SQL generation, identifier quoting, and dialect-specific string casts.
    - End-to-end DuckDB parity evaluation against views and CSV-backed datasets.
    - Initial-run approval of shared empty values and baselined detection of lost values.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import pytest
from pydantic import TypeAdapter

from datapulse.checks.cross_table_comparison import (
    MAX_DIAGNOSTIC_VALUES,
    CrossTableComparisonCheck,
    _quote_for_dialect,
    find_best_match,
    normalize_domain_value,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import (
    CheckSpec,
    CrossTableComparisonCheckSpec,
    PluginCheckSpec,
    TargetEnvironment,
)
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    FakeSparkSession,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
    duckdb_ctx,
)

TARGET_ENVIRONMENT: tuple[TargetEnvironment, ...] = (
    "DEV",
    "TEST",
    "UAT",
    "PROD",
)

BASELINE_VIEW = "baseline_view"

_ROWS_AB = "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS t(id, val)"


# ----------------------------------------------------------------------------
# Helpers & fixtures
# ----------------------------------------------------------------------------
def _build_baseline(
    *,
    dataset_name: str = "test_dataset",
    version: int = 1,
    origin: BaselineOrigin = BaselineOrigin.EXPLICIT_UPDATE,
    columns_spec: dict[str, tuple[str, dict[str, float]]] | None = None,
    created_by: str = "test_suite",
) -> SchemaBaseline:
    """Construct a valid SchemaBaseline using real domain models.

    The check only reads `.version` and uses presence as a mode switch, so the
    default column payload is deliberately minimal.
    """
    raw_cols = columns_spec if columns_spec is not None else {"val": ("VARCHAR", {})}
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


def _two_views(con: Any, target_sql: str, baseline_sql: str) -> None:
    """Create the target and baseline views side by side from inline SQL."""
    create_view(con, target_sql)
    create_view(con, baseline_sql, view_name=BASELINE_VIEW)


def _single_row_views(con: Any, target_val: str, baseline_val: str) -> None:
    """One joined row whose compare values are SQL literals (e.g. `NULL::VARCHAR`)."""
    _two_views(
        con,
        f"SELECT 1 AS id, {target_val} AS val",
        f"SELECT 1 AS id, {baseline_val} AS val",
    )


@pytest.fixture(params=TARGET_ENVIRONMENT)
def target_environment(request) -> TargetEnvironment:
    return request.param


@pytest.fixture
def make_check(severity):
    """Factory so each test states only what it cares about.

    `schema_baseline` defaults to None on purpose: absence is a meaningful mode
    here (initial run, null/blank values approved), not a missing dependency.
    """

    def _make(
        *,
        baseline_table: Any = BASELINE_VIEW,
        join_keys: Any = ("id",),
        compare_columns: Any = ("val",),
        name: str = "cross_table_check",
        **kw: Any,
    ) -> CrossTableComparisonCheck:
        kw.setdefault("severity", severity)
        return CrossTableComparisonCheck(
            name=name,
            baseline_table=baseline_table,
            join_keys=join_keys,
            compare_columns=compare_columns,
            **kw,
        )

    return _make


@pytest.fixture
def sql_log(monkeypatch):
    """Record every query the check pushes down, still executing it for real."""
    issued: list[str] = []
    original = QualityGateExecutionContext.execute_sql_query

    def _spy(self, query, *args, **kwargs):
        issued.append(query)
        return original(self, query, *args, **kwargs)

    monkeypatch.setattr(QualityGateExecutionContext, "execute_sql_query", _spy)
    return issued


def _break_nth_query(monkeypatch, nth: int) -> None:
    """Make the nth pushed-down query raise; earlier ones run normally."""
    original = QualityGateExecutionContext.execute_sql_query
    calls = {"n": 0}

    def _flaky(self, query, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == nth:
            raise RuntimeError("engine exploded")
        return original(self, query, *args, **kwargs)

    monkeypatch.setattr(QualityGateExecutionContext, "execute_sql_query", _flaky)


# ============================================================================
#   Pure helpers
# ============================================================================
class TestNormalizeDomainValue:
    def test_none_stays_none(self):
        assert normalize_domain_value(None) is None

    @pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
    def test_blank_becomes_none_by_default(self, blank):
        assert normalize_domain_value(blank) is None

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_preserved_as_empty_string_when_not_treated_as_null(self, blank):
        assert normalize_domain_value(blank, treat_blank_as_null=False) == ""

    def test_strips_and_casefolds(self):
        assert normalize_domain_value("  Active ") == "active"

    def test_casefold_handles_what_lower_does_not(self):
        # casefold maps "ß" -> "ss"; str.lower() would leave it alone.
        assert normalize_domain_value("Straße") == "strasse"

    def test_non_string_values_are_stringified(self):
        assert normalize_domain_value(42) == "42"


class TestFindBestMatch:
    def test_empty_candidates_returns_no_match(self):
        assert find_best_match("abc", []) == (None, 0.0)

    def test_no_character_overlap_returns_no_match(self):
        assert find_best_match("abc", ["xyz"]) == (None, 0.0)

    def test_exact_match_ignores_case_and_returns_original_casing(self):
        assert find_best_match("active", ["Active"]) == ("Active", 1.0)

    def test_picks_highest_ratio(self):
        match, score = find_best_match("activ", ["inactive", "active"])
        assert match == "active"
        assert score == pytest.approx(10 / 11)

    def test_tie_keeps_first_candidate(self):
        # Strict `>` comparison means a later equal score never displaces the first.
        match, _ = find_best_match("abc", ["abd", "abe"])
        assert match == "abd"

    def test_accepts_any_iterable(self):
        match, _ = find_best_match("abc", iter(["abc"]))
        assert match == "abc"


class TestQuoteForDialect:
    def test_duckdb_column_uses_double_quotes(self):
        assert _quote_for_dialect("id", "duckdb") == '"id"'

    def test_databricks_column_uses_backticks(self):
        assert _quote_for_dialect("id", "databricks") == "`id`"

    @pytest.mark.parametrize(
        ("dialect", "quote"), [("duckdb", '"'), ("databricks", "`")]
    )
    def test_relation_is_wrapped_in_dialect_quote(self, dialect, quote):
        quoted = _quote_for_dialect(
            DIALECT_VIEW_NAMES[dialect], dialect, kind="relation"
        )
        assert quoted.startswith(quote) and quoted.endswith(quote)


# ============================================================================
#   Construction & from_spec
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = CrossTableComparisonCheck(
            baseline_table="b", join_keys=["id"], compare_columns=["val"]
        )
        assert check.name == "cross_table_comparison"
        assert check.severity == Severity.CRITICAL
        assert check.max_mismatch_ratio == 0.0
        assert check.schema_baseline is None
        assert check.target_environment is None
        assert check.fuzzy_tolerance == 0.85
        assert check.include_value_samples is False
        assert check.max_sample_values == 10
        assert check.treat_blank_as_null is True

    def test_baseline_table_is_stripped(self, make_check):
        assert make_check(baseline_table="  b  ").baseline_table == "b"

    def test_non_string_baseline_table_collapses_to_empty(self, make_check):
        # Deferred to _validate_config so the failure surfaces as a config error.
        assert make_check(baseline_table=None).baseline_table == ""

    def test_columns_are_materialized_as_str_tuples(self, make_check):
        check = make_check(join_keys=iter(["id"]), compare_columns=[1, "val"])
        assert check.join_keys == ("id",)
        assert check.compare_columns == ("1", "val")

    def test_name_and_severity_passthrough(self, make_check, severity):
        check = make_check(name="custom_parity", severity=severity)
        assert (check.name, check.severity) == ("custom_parity", severity)


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> CrossTableComparisonCheckSpec:
        fields: dict[str, Any] = {
            # Discriminator literal: verify against CrossTableComparisonCheckSpec.
            "type": "cross_table_comparison",
            "name": "parity_check",
            "baseline_table": "prod_baseline",
            "join_keys": ("id",),
            "compare_columns": ("val", "status"),
            "max_mismatch_ratio": 0.05,
        }
        fields.update(overrides)
        return CrossTableComparisonCheckSpec(**fields)

    def test_builds_check_from_spec(self, target_environment):
        check = CrossTableComparisonCheck.from_spec(
            self._spec(
                target_environment=target_environment,
                fuzzy_tolerance=0.9,
                include_value_samples=True,
                max_sample_values=5,
                treat_blank_as_null=False,
            )
        )
        assert check.name == "parity_check"
        assert check.baseline_table == "prod_baseline"
        assert check.join_keys == ("id",)
        assert check.compare_columns == ("val", "status")
        assert check.max_mismatch_ratio == 0.05
        assert check.target_environment == target_environment
        assert check.fuzzy_tolerance == 0.9
        assert check.include_value_samples is True
        assert check.max_sample_values == 5
        assert check.treat_blank_as_null is False

    def test_schema_baseline_is_optional(self):
        assert CrossTableComparisonCheck.from_spec(self._spec()).schema_baseline is None

    def test_schema_baseline_is_attached_by_identity(self):
        base = _build_baseline()
        check = CrossTableComparisonCheck.from_spec(self._spec(), schema_baseline=base)
        assert check.schema_baseline is base

    def test_explicit_severity_propagates(self):
        check = CrossTableComparisonCheck.from_spec(
            self._spec(severity=Severity.WARNING)
        )
        assert check.severity is Severity.WARNING

    def test_rejects_non_cross_table_spec(self):
        plugin = PluginCheckSpec(type="custom", name="p")
        with pytest.raises(
            TypeError,
            match="expects CrossTableComparisonCheckSpec, got PluginCheckSpec",
        ):
            CrossTableComparisonCheck.from_spec(plugin)

    def test_rejects_unexpected_runtime_deps(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            CrossTableComparisonCheck.from_spec(self._spec(), extra_dep=123)

    @pytest.mark.parametrize("bad", ["baseline", 7, {"version": 1}])
    def test_rejects_wrong_type_schema_baseline(self, bad):
        with pytest.raises(TypeError, match="expects 'schema_baseline'"):
            CrossTableComparisonCheck.from_spec(self._spec(), schema_baseline=bad)

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "cross_table_comparison",
                "name": "x1",
                "baseline_table": "prod_baseline",
                "join_keys": ["id"],
                "compare_columns": ["val"],
            }
        )
        assert isinstance(spec, CrossTableComparisonCheckSpec)
        check = CrossTableComparisonCheck.from_spec(spec)
        assert check.compare_columns == ("val",)


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    def test_passes_when_valid_and_columns_exist(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        assert make_check().pre_check(duckdb_ctx(con)) is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"baseline_table": ""}, "baseline_table", id="empty-baseline"),
            pytest.param(
                {"baseline_table": "  "}, "baseline_table", id="blank-baseline"
            ),
            pytest.param(
                {"baseline_table": None}, "baseline_table", id="none-baseline"
            ),
            pytest.param({"join_keys": ()}, "join_keys", id="no-join-keys"),
            pytest.param({"compare_columns": ()}, "compare_columns", id="no-compare"),
            pytest.param({"join_keys": ("id", " ")}, "identifiers", id="blank-key"),
            pytest.param({"compare_columns": ("",)}, "identifiers", id="blank-compare"),
        ],
    )
    def test_rejects_invalid_structure(self, con, make_check, kwargs, match):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        with pytest.raises(CheckConfigurationError):
            make_check(**kwargs).pre_check(duckdb_ctx(con))

    @pytest.mark.parametrize(
        ("param", "bad"),
        [
            ("max_mismatch_ratio", -0.01),
            ("max_mismatch_ratio", 1.01),
            ("max_mismatch_ratio", float("nan")),
            ("max_mismatch_ratio", float("inf")),
            ("max_mismatch_ratio", True),  # bool is an int subclass; explicitly refused
            ("max_mismatch_ratio", "0.1"),
            ("max_mismatch_ratio", None),
            ("fuzzy_tolerance", -0.01),
            ("fuzzy_tolerance", 1.01),
            ("fuzzy_tolerance", float("nan")),
            ("fuzzy_tolerance", False),
            ("fuzzy_tolerance", "0.5"),
            ("max_sample_values", 0),
            ("max_sample_values", 101),
            ("max_sample_values", True),
            ("max_sample_values", 5.0),  # float rejected even when integral
            ("max_sample_values", "5"),
        ],
    )
    def test_rejects_out_of_range_or_mistyped_numeric_params(
        self, con, make_check, param, bad
    ):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        with pytest.raises(CheckConfigurationError, match=param):
            make_check(**{param: bad}).pre_check(duckdb_ctx(con))

    @pytest.mark.parametrize(
        ("param", "edge"),
        [
            ("max_mismatch_ratio", 0.0),
            ("max_mismatch_ratio", 1.0),
            ("max_mismatch_ratio", 1),  # int is a valid number
            ("fuzzy_tolerance", 0.0),
            ("fuzzy_tolerance", 1.0),
            ("max_sample_values", 1),
            ("max_sample_values", 100),
        ],
    )
    def test_accepts_inclusive_bounds(self, con, make_check, param, edge):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        assert make_check(**{param: edge}).pre_check(duckdb_ctx(con)) is None

    def test_missing_baseline_relation_raises_configuration_error(
        self, con, make_check
    ):
        create_view(con, _ROWS_AB)
        with pytest.raises(CheckConfigurationError, match="no_such_view"):
            make_check(baseline_table="no_such_view").pre_check(duckdb_ctx(con))

    def test_column_missing_from_target_is_rejected(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        with pytest.raises(
            CheckValidationError, match="'ghost' does not exist in target relation"
        ):
            make_check(compare_columns=("ghost",)).pre_check(duckdb_ctx(con))

    def test_column_missing_from_baseline_only_is_rejected(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'a' AS val, 'x' AS extra",
            "SELECT 1 AS id, 'a' AS val",
        )
        with pytest.raises(
            CheckValidationError, match="'extra' does not exist in baseline relation"
        ):
            make_check(compare_columns=("extra",)).pre_check(duckdb_ctx(con))

    def test_join_key_missing_from_baseline_is_rejected(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'a' AS val",
            "SELECT 'a' AS val",
        )
        with pytest.raises(
            CheckValidationError, match="'id' does not exist in baseline relation"
        ):
            make_check().pre_check(duckdb_ctx(con))

    @pytest.mark.parametrize(
        ("dialect", "quote"), [("duckdb", '"'), ("databricks", "`")]
    )
    def test_baseline_describe_uses_dialect_quoting(self, make_check, dialect, quote):
        conn = MockConnection(describe_rows=[("id",), ("val",)])
        ctx = build_runtime_context(conn, DIALECT_VIEW_NAMES[dialect], dialect=dialect)
        baseline = "catalog.schema.baseline" if dialect == "databricks" else "baseline"

        make_check(baseline_table=baseline).pre_check(ctx)

        baseline_describes = [
            q for q in conn.executed_queries if "baseline" in q and "DESCRIBE" in q
        ]
        assert baseline_describes and quote in baseline_describes[0]


# ============================================================================
#   run_check
# ============================================================================
class TestRunCheck:
    # ---- parity & thresholds ------------------------------------------------
    def test_identical_data_passes_with_clean_metrics(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)

        status, reason, message, metrics = make_check().run_check(duckdb_ctx(con))

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "passed within mismatch threshold" in message
        assert metrics["total_joined_rows"] == 2
        assert metrics["matched_rows"] == 2
        assert metrics["mismatched_rows"] == 0
        assert metrics["mismatch_ratio"] == 0.0
        assert metrics["column_breakdown"] == {
            "val": {
                "mismatched_rows": 0,
                "null_transition_rows": 0,
                "approved_empty_rows": 0,
            }
        }
        assert metrics["fuzzy_near_matches"] == {}

    def test_value_difference_fails_with_unapproved_value_reason(self, con, make_check):
        _two_views(
            con,
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'c'),(4,'d')) AS t(id, val)",
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'c'),(4,'X')) AS t(id, val)",
        )

        status, reason, message, metrics = make_check().run_check(duckdb_ctx(con))

        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
        )
        assert "1 mismatched row(s) across 4 joined row(s)" in message
        assert metrics["mismatched_rows"] == 1
        assert metrics["matched_rows"] == 3
        assert metrics["mismatch_ratio"] == 0.25

    @pytest.mark.parametrize(
        ("max_ratio", "expected"),
        [
            (0.25, CheckStatus.PASSED),  # ratio == threshold is allowed (<=)
            (0.24, CheckStatus.FAILED),
            (1.0, CheckStatus.PASSED),
        ],
    )
    def test_threshold_boundary_is_inclusive(
        self, con, make_check, max_ratio, expected
    ):
        _two_views(
            con,
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'c'),(4,'d')) AS t(id, val)",
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'c'),(4,'X')) AS t(id, val)",
        )
        status, _, _, _ = make_check(max_mismatch_ratio=max_ratio).run_check(
            duckdb_ctx(con)
        )
        assert status is expected

    def test_threshold_compares_unrounded_ratio_but_reports_rounded(
        self, con, make_check
    ):
        # 1/3 = 0.33333…; reported as 0.3333, but 0.33333 > 0.3333 must still fail.
        _two_views(
            con,
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'c')) AS t(id, val)",
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'X')) AS t(id, val)",
        )
        status, _, _, metrics = make_check(max_mismatch_ratio=0.3333).run_check(
            duckdb_ctx(con)
        )
        assert status is CheckStatus.FAILED
        assert metrics["mismatch_ratio"] == 0.3333

    def test_zero_joined_rows_passes_vacuously(self, con, make_check):
        _two_views(con, "SELECT 1 AS id, 'a' AS val", "SELECT 2 AS id, 'a' AS val")

        status, reason, message, metrics = make_check().run_check(duckdb_ctx(con))

        # SUM() over zero rows is NULL in SQL; the `or 0` coercion must absorb it.
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "0 joined rows" in message
        assert metrics["total_joined_rows"] == 0
        assert metrics["matched_rows"] == 0
        assert metrics["mismatch_ratio"] == 0.0

    # ---- join semantics -----------------------------------------------------
    def test_inner_join_ignores_rows_without_a_counterpart(self, con, make_check):
        _two_views(
            con,
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'zzz')) AS t(id, val)",
            "SELECT * FROM (VALUES (1,'a'),(2,'b'),(99,'q')) AS t(id, val)",
        )
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert metrics["total_joined_rows"] == 2
        assert metrics["mismatched_rows"] == 0

    def test_duplicate_baseline_keys_fan_out_the_join(self, con, make_check):
        # Characterization: non-unique baseline keys multiply joined rows, which
        # dilutes the mismatch ratio. This pins the behavior so a change is deliberate.
        _two_views(
            con,
            "SELECT 1 AS id, 'a' AS val",
            "SELECT * FROM (VALUES (1,'a'),(1,'a')) AS t(id, val)",
        )
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert metrics["total_joined_rows"] == 2

    def test_composite_join_keys_must_all_match(self, con, make_check):
        _two_views(
            con,
            "SELECT * FROM (VALUES (1,1,'x'),(1,2,'y')) AS t(k1, k2, val)",
            "SELECT * FROM (VALUES (1,1,'x'),(1,2,'z')) AS t(k1, k2, val)",
        )
        _, _, _, metrics = make_check(join_keys=("k1", "k2")).run_check(
            duckdb_ctx(con)
        )
        # Joining on k1 alone would fan out to 4 rows.
        assert metrics["total_joined_rows"] == 2
        assert metrics["mismatched_rows"] == 1

    # ---- value comparison semantics ----------------------------------------
    def test_values_compare_after_cast_to_string(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 10 AS val",
            "SELECT 1 AS id, '10' AS val",
        )
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert metrics["mismatched_rows"] == 0

    def test_sql_comparison_is_case_sensitive(self, con, make_check):
        # Case-folding exists only in the fuzzy diagnostics, not the parity predicate.
        _single_row_views(con, "'Active'", "'active'")
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert metrics["mismatched_rows"] == 1

    def test_row_with_several_bad_columns_counts_once_but_breaks_down_per_column(
        self, con, make_check
    ):
        _two_views(
            con,
            "SELECT 1 AS id, 'a' AS c1, 'b' AS c2, 'c' AS c3",
            "SELECT 1 AS id, 'X' AS c1, 'Y' AS c2, 'c' AS c3",
        )
        _, _, _, metrics = make_check(compare_columns=("c1", "c2", "c3")).run_check(
            duckdb_ctx(con)
        )
        assert metrics["mismatched_rows"] == 1
        assert metrics["mismatch_ratio"] == 1.0
        assert {
            c: v["mismatched_rows"] for c, v in metrics["column_breakdown"].items()
        } == {
            "c1": 1,
            "c2": 1,
            "c3": 0,
        }

    # ---- null / blank policy ------------------------------------------------
    @pytest.mark.parametrize(
        ("target", "baseline", "has_baseline", "mismatched", "null_trans", "approved"),
        [
            pytest.param(
                "NULL::VARCHAR", "NULL::VARCHAR", False, 0, 0, 1, id="both-null-initial"
            ),
            pytest.param(
                "NULL::VARCHAR",
                "NULL::VARCHAR",
                True,
                0,
                0,
                0,
                id="both-null-baselined",
            ),
            pytest.param("''", "'   '", False, 0, 0, 1, id="both-blank-initial"),
            pytest.param(
                "NULL::VARCHAR", "'x'", False, 0, 0, 0, id="lost-value-initial"
            ),
            pytest.param(
                "NULL::VARCHAR", "'x'", True, 1, 1, 0, id="lost-value-baselined"
            ),
            pytest.param(
                "'x'", "NULL::VARCHAR", False, 1, 0, 0, id="gained-value-initial"
            ),
            pytest.param(
                "'x'", "NULL::VARCHAR", True, 1, 1, 0, id="gained-value-baselined"
            ),
        ],
    )
    def test_null_and_empty_policy_matrix(
        self,
        con,
        make_check,
        target,
        baseline,
        has_baseline,
        mismatched,
        null_trans,
        approved,
    ):
        _single_row_views(con, target, baseline)
        check = make_check(schema_baseline=_build_baseline() if has_baseline else None)

        _, _, _, metrics = check.run_check(duckdb_ctx(con))

        assert metrics["mismatched_rows"] == mismatched
        assert metrics["null_transition_count"] == null_trans
        assert metrics["approved_empty_count"] == approved
        assert metrics["baseline_present"] is has_baseline

    @pytest.mark.parametrize(
        ("treat_blank_as_null", "expected_mismatches"),
        [(True, 0), (False, 1)],
    )
    def test_treat_blank_as_null_toggles_blank_vs_null_equivalence(
        self, con, make_check, treat_blank_as_null, expected_mismatches
    ):
        _single_row_views(con, "'   '", "NULL::VARCHAR")
        check = make_check(
            schema_baseline=_build_baseline(),
            treat_blank_as_null=treat_blank_as_null,
        )
        _, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert metrics["mismatched_rows"] == expected_mismatches

    # ---- metrics ------------------------------------------------------------
    def test_metrics_echo_run_context(self, con, make_check, target_environment):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        _, _, _, metrics = make_check(
            schema_baseline=_build_baseline(version=7),
            target_environment=target_environment,
        ).run_check(duckdb_ctx(con))

        assert metrics["target_environment"] == target_environment
        assert metrics["baseline_table"] == BASELINE_VIEW
        assert metrics["baseline_present"] is True
        assert metrics["baseline_version"] == 7

    def test_metrics_without_schema_baseline(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert metrics["baseline_present"] is False
        assert metrics["baseline_version"] is None

    # ---- diagnostics: fuzzy suggestions & samples --------------------------
    def test_fuzzy_suggests_near_baseline_value_with_normalized_key(
        self, con, make_check
    ):
        _single_row_views(con, "'Activ'", "'active'")

        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))

        # 2*5 / (5+6) = 0.909; the key is the casefolded target, the suggestion keeps baseline casing.
        assert metrics["fuzzy_near_matches"] == {
            "activ": {"suggested_match": "active", "similarity": 0.909}
        }

    @pytest.mark.parametrize(
        ("target", "tolerance"),
        [
            pytest.param("'zzz'", 0.85, id="too-dissimilar"),
            pytest.param("'activ'", 1.0, id="tolerance-demands-exact"),
        ],
    )
    def test_fuzzy_stays_empty_below_tolerance(
        self, con, make_check, target, tolerance
    ):
        _single_row_views(con, target, "'active'")
        _, _, _, metrics = make_check(fuzzy_tolerance=tolerance).run_check(
            duckdb_ctx(con)
        )
        assert metrics["fuzzy_near_matches"] == {}

    def test_samples_absent_unless_requested(self, con, make_check):
        _single_row_views(con, "'a'", "'b'")
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert "mismatch_samples" not in metrics

    def test_samples_report_first_compare_column_pairs(self, con, make_check):
        _single_row_views(con, "'Activ'", "'active'")
        _, _, _, metrics = make_check(include_value_samples=True).run_check(
            duckdb_ctx(con)
        )
        assert metrics["mismatch_samples"] == [
            {"column": "val", "target_value": "Activ", "baseline_value": "active"}
        ]

    def test_samples_are_capped_by_max_sample_values(self, con, make_check):
        _two_views(
            con,
            "SELECT i AS id, 'x' || CAST(i AS VARCHAR) AS val FROM range(5) AS r(i)",
            "SELECT i AS id, 'y' || CAST(i AS VARCHAR) AS val FROM range(5) AS r(i)",
        )
        _, _, _, metrics = make_check(
            include_value_samples=True, max_sample_values=2
        ).run_check(duckdb_ctx(con))

        assert metrics["mismatched_rows"] == 5
        assert len(metrics["mismatch_samples"]) == 2

    def test_diagnostic_query_skipped_when_nothing_mismatches(
        self, con, make_check, sql_log
    ):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        make_check(include_value_samples=True).run_check(duckdb_ctx(con))
        assert len(sql_log) == 1

    def test_diagnostic_query_skipped_when_fuzzy_off_and_no_samples(
        self, con, make_check, sql_log
    ):
        _single_row_views(con, "'a'", "'b'")
        make_check(fuzzy_tolerance=0.0, include_value_samples=False).run_check(
            duckdb_ctx(con)
        )
        assert len(sql_log) == 1

    def test_diagnostic_query_runs_on_mismatch_by_default(
        self, con, make_check, sql_log
    ):
        _single_row_views(con, "'a'", "'b'")
        make_check().run_check(duckdb_ctx(con))
        assert len(sql_log) == 2

    def test_diagnostic_query_limit_never_drops_below_cap(
        self, con, make_check, sql_log
    ):
        _single_row_views(con, "'a'", "'b'")
        make_check(max_sample_values=3).run_check(duckdb_ctx(con))
        assert f"LIMIT {MAX_DIAGNOSTIC_VALUES}" in sql_log[-1]

    # ---- failure paths ------------------------------------------------------
    def test_run_check_revalidates_config(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        with pytest.raises(CheckConfigurationError, match="max_mismatch_ratio"):
            make_check(max_mismatch_ratio=2.0).run_check(duckdb_ctx(con))

    def test_aggregate_query_failure_is_wrapped(self, con, make_check):
        # No pre_check here, so a column absent from both views reaches the engine.
        _two_views(con, _ROWS_AB, _ROWS_AB)
        with pytest.raises(CheckExecutionError):
            make_check(compare_columns=("ghost",)).run_check(duckdb_ctx(con))

    def test_sample_query_failure_is_wrapped_with_its_own_message(
        self, con, make_check, monkeypatch
    ):
        _single_row_views(con, "'a'", "'b'")
        _break_nth_query(monkeypatch, nth=2)
        with pytest.raises(
            CheckExecutionError, match="Failed to retrieve mismatch samples"
        ):
            make_check().run_check(duckdb_ctx(con))


# ============================================================================
#   evaluate() lifecycle, telemetry, and severity/exit behavior
# ============================================================================
class TestEvaluateOutcomes:
    def test_pass_outcome(self, con, make_check, severity):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        result = make_check().evaluate(duckdb_ctx(con))

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "cross_table_check"
        assert result.check_type == "CrossTableComparisonCheck"
        assert result.severity is severity

    def test_fail_outcome_on_mismatch(self, con, make_check):
        _single_row_views(con, "'a'", "'b'")
        result = make_check().evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.UNAPPROVED_VALUE_FOUND,
        )
        assert result.metrics["mismatched_rows"] == 1

    # Missing columns (target or baseline) are a data-contract violation, not a
    # misconfiguration: CheckValidationError -> FAILED/COLUMN_MISSING, matching the
    # drift check. A missing baseline *relation* stays a configuration error below.
    @pytest.mark.parametrize(
        ("target_sql", "baseline_sql", "compare"),
        [
            pytest.param(_ROWS_AB, _ROWS_AB, "ghost", id="missing-in-both"),
            pytest.param(
                "SELECT 1 AS id, 'a' AS val, 'x' AS extra",
                "SELECT 1 AS id, 'a' AS val",
                "extra",
                id="missing-in-baseline-only",
            ),
        ],
    )
    def test_missing_column_maps_to_failed_column_missing(
        self, con, make_check, target_sql, baseline_sql, compare
    ):
        _two_views(con, target_sql, baseline_sql)
        result = make_check(compare_columns=(compare,)).evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_missing_baseline_relation_maps_to_error_configuration_invalid(
        self, con, make_check
    ):
        create_view(con, _ROWS_AB)
        result = make_check(baseline_table="no_such_view").evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_invalid_ratio_maps_to_error_configuration_invalid(self, con, make_check):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        result = make_check(max_mismatch_ratio=-1.0).evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_engine_failure_in_run_check_maps_to_error(
        self, con, make_check, monkeypatch
    ):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        _break_nth_query(monkeypatch, nth=1)
        result = make_check().evaluate(duckdb_ctx(con))

        assert result.status is CheckStatus.ERROR
        assert result.metrics["failed_stage"] == "run_check"

    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con, make_check
    ):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        ctx = duckdb_ctx(con)
        check = make_check(include_value_samples=True)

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
    def test_mismatch_blocks_only_when_critical(self, con, make_check, sev):
        _single_row_views(con, "'a'", "'b'")
        result = make_check(severity=sev).evaluate(duckdb_ctx(con))

        blocking = sev is Severity.CRITICAL
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )


# ============================================================================
#   Databricks dialect (SQL shape only; no cluster)
# ============================================================================
class TestDatabricksDialect:
    # NOTE: relies on build_runtime_context wrapping FakeSparkSession in the
    # Spark adapter. If this class errors on setup, check that wiring first.
    @staticmethod
    def _session_and_ctx():
        session = FakeSparkSession(
            describe_rows=[("id",), ("val",)],
            aggregate={
                "total_joined_rows": 2,
                "mismatched_rows": 0,
                "col_mismatch_0": 0,
                "col_null_trans_0": 0,
                "col_approved_empty_0": 0,
            },
        )
        ctx = build_runtime_context(
            session, DIALECT_VIEW_NAMES["databricks"], dialect="databricks"
        )
        return session, ctx

    def test_aggregate_sql_uses_backticks_and_string_casts(self, make_check):
        session, ctx = self._session_and_ctx()

        status, _, _, _ = make_check(
            baseline_table="catalog.schema.baseline"
        ).run_check(ctx)

        query = session.executed_queries[-1]
        assert status is CheckStatus.PASSED
        assert "`" in query
        assert "AS STRING" in query
        assert "AS VARCHAR" not in query

    def test_aggregate_sql_uses_varchar_casts_on_duckdb(self, con, make_check, sql_log):
        _two_views(con, _ROWS_AB, _ROWS_AB)
        make_check().run_check(duckdb_ctx(con))
        assert "AS VARCHAR" in sql_log[0]
        assert "AS STRING" not in sql_log[0]


# ============================================================================
#   Real DuckDB integration
# ============================================================================
class TestAgainstRealDuckDB:
    @staticmethod
    def _csv_views(con: Any, csv_path: Any, *, baseline_patient_103: str) -> Any:
        """Target = the CSV; baseline = the same CSV with row 103's patient_code overridden."""
        src = f"read_csv_auto('{csv_path.as_posix()}')"
        create_view(con, f"SELECT * FROM {src}", view_name=DIALECT_VIEW_NAMES["duckdb"])
        create_view(
            con,
            "SELECT batch_id, "
            f"CASE WHEN batch_id = 103 THEN {baseline_patient_103} ELSE patient_code END "
            "AS patient_code, confidence_score "
            f"FROM {src}",
            view_name=BASELINE_VIEW,
        )
        return build_runtime_context(
            con, DIALECT_VIEW_NAMES["duckdb"], dialect="duckdb"
        )

    @staticmethod
    def _check(make_check: Any, **kw: Any) -> CrossTableComparisonCheck:
        return make_check(
            join_keys=("batch_id",),
            compare_columns=("patient_code", "confidence_score"),
            **kw,
        )

    def test_csv_self_comparison_initial_run_approves_shared_null(
        self, con, sample_csv_path, make_check
    ):
        ctx = self._csv_views(
            con, sample_csv_path, baseline_patient_103="NULL::VARCHAR"
        )
        result = self._check(make_check).evaluate(ctx)

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["total_joined_rows"] == 3
        # Row 103's NULL patient_code is on both sides: approved, not a mismatch.
        assert result.metrics["approved_empty_count"] == 1
        assert result.metrics["null_transition_count"] == 0

    def test_csv_self_comparison_with_schema_baseline_has_nothing_to_approve(
        self, con, sample_csv_path, make_check
    ):
        ctx = self._csv_views(
            con, sample_csv_path, baseline_patient_103="NULL::VARCHAR"
        )
        result = self._check(make_check, schema_baseline=_build_baseline()).evaluate(
            ctx
        )

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["approved_empty_count"] == 0
        assert result.metrics["null_transition_count"] == 0

    def test_lost_value_passes_initially_but_fails_once_baselined(
        self, con, sample_csv_path, make_check
    ):
        # Baseline has 'PT-003' where the target now has NULL: the same data is
        # tolerated on a first run and flagged once a schema baseline exists.
        ctx = self._csv_views(con, sample_csv_path, baseline_patient_103="'PT-003'")

        initial = self._check(make_check).evaluate(ctx)
        assert_check_outcome(initial, status=CheckStatus.PASSED, reason_code=None)

        baselined = self._check(make_check, schema_baseline=_build_baseline()).evaluate(
            ctx
        )
        assert_check_outcome(
            baselined,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.UNAPPROVED_VALUE_FOUND,
        )
        assert baselined.metrics["null_transition_count"] == 1
        column_breakdown = cast(
            dict[str, dict[str, Any]], baselined.metrics["column_breakdown"]
        )
        assert column_breakdown["patient_code"]["null_transition_rows"] == 1
        assert column_breakdown["confidence_score"]["mismatched_rows"] == 0
