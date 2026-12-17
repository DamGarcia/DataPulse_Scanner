"""Unit tests for the all-columns pattern anomaly check and its lifecycle contracts.

Verifies:
    - Pure helpers: strict-int coercion, single-row extraction, column normalization,
      and name summarization.
    - Construction defaults, `columns` normalization (None = every column), and rejection
      of bare strings, empty/duplicate/non-string columns, bad regexes, and bad ratios.
    - Spec contract: `columns` defaults to None, legacy `column` is rejected, and empty or
      duplicate `columns` fail at the configuration boundary.
    - Construction from declarative specs, including the discriminated-union round trip.
    - Pre-check validation of configuration, explicit-column presence, and mutated state.
    - Single-column and explicit-subset audits against DuckDB for every rule family:
      regex, whitespace, special characters, embedded UoM, and date formats.
    - All-columns mode: catalog discovery, per-column (not pooled) ratio judgment,
      all-null column skipping, metric aggregation, and non-identifier column names.
    - SQL shape: one aggregate query per batch, positional aliases, identifier quoting,
      and column batching.
    - Defensive handling of malformed driver results, invalid counts (with column
      attribution), and database exceptions.
    - Lifecycle outcome classification, telemetry, reserved metric isolation, JSON
      round trips, severity-based blocking, and exit-code derivation.
    - End-to-end spec -> check -> evaluate against DuckDB views.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from datapulse.checks.pattern_anomaly import (
    PatternAnomalyCheck,
    _coerce_strict_int,
    _domain_value_issues,
    _extract_single_row,
    _is_strict_int,
    _normalize_columns,
    _summarize_names,
)
from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.spec.specifications import (
    CheckSpec,
    DataPatternAnomalyCheckSpec,
    PluginCheckSpec,
)
from tests.unit.unit_test_utils import (
    MockConnection,
    assert_check_outcome,
    create_view,
    duckdb_ctx,
)

_CHECK_MODULE = "datapulse.checks.pattern_anomaly"

# Whitespace-only rule set: two SQL rules (multi_spacing, surrounding_whitespace), so each
# column block in a mocked result row is [audited, multi, surrounding, anomalous] = 4 wide.
_WS_ONLY: dict[str, Any] = {"pattern": None, "check_whitespace": True}


# ----------------------------------------------------------------------------
# Helpers and fixtures
# ----------------------------------------------------------------------------
@dataclass
class _Cursor:
    rows: list[Any]

    def fetchall(self):
        return self.rows


@pytest.fixture
def make_check(severity):
    """Factory so each test states only the configuration it needs."""

    def _make(
        *,
        columns: Sequence[str] | None = ("code",),
        pattern: str | None = r"^[A-Z]{3}$",
        check_whitespace: bool = False,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
        name: str = "pattern_audit_check",
    ) -> PatternAnomalyCheck:
        return PatternAnomalyCheck(
            name=name,
            severity=severity,
            columns=columns,
            pattern=pattern,
            check_whitespace=check_whitespace,
            check_special_chars=check_special_chars,
            check_embedded_uom=check_embedded_uom,
            audit_date_formats=audit_date_formats,
            max_anomaly_ratio=max_anomaly_ratio,
        )

    return _make


def _spec(**overrides: Any) -> DataPatternAnomalyCheckSpec:
    fields: dict[str, Any] = {
        "type": "data_pattern_anomaly",
        "name": "pattern_spec_check",
        "columns": ["code"],
        "pattern": r"^[A-Z]{3}$",
        "check_whitespace": True,
        "check_special_chars": False,
        "check_embedded_uom": False,
        "audit_date_formats": False,
        "max_anomaly_ratio": 0.1,
    }
    fields.update(overrides)
    return DataPatternAnomalyCheckSpec(**fields)


def _run_with_rows(
    check: PatternAnomalyCheck,
    context: Any,
    row: tuple[Any, ...],
):
    proxy = MockConnection(rows=[row])
    overridden = replace(context, engine=proxy)
    result = check.run_check(overridden)
    return result, proxy.executed_queries


def _patch_catalog(monkeypatch: pytest.MonkeyPatch, names: Sequence[str]) -> None:
    """Make catalog discovery deterministic when the engine is replaced by a mock.

    A mocked engine would otherwise answer the metadata query with the canned
    aggregate row, which is not a valid DESCRIBE/PRAGMA result.
    """
    monkeypatch.setattr(
        QualityGateExecutionContext,
        "get_column_types",
        lambda self: {name: "VARCHAR" for name in names},
    )


def test_domain_value_rules_match_reference_anomaly_families():
    rows = [
        {
            "request_id": "r-1",
            "recorded_value": "12 mg/ml",
            "acceptance_criteria": "≥ 10 %",
            "condition": "2 / 3 and 1/2",
            "manufacturing_site_name": "North–Plant",
            "recorded_value_text": "2025-01-01",
            "test_item": "  item",
            "created_on": "2025-01-01",
            "approved_on": "2025-01-01 12:00:00",
        },
        {
            "request_id": "r-2",
            "recorded_value": "2025-01-02",
            "acceptance_criteria": ">= 10%",
            "condition": "1/2/2025",
            "manufacturing_site_name": "North-Plant",
            "recorded_value_text": "01/02/2025",
            "test_item": "item",
            "created_on": "2025-01-02 12:00:00",
            "approved_on": "2025-01-02 12:00:00",
        },
    ]

    issues = _domain_value_issues(rows, "target")
    issue_types = {issue["issue"] for issue in issues}

    assert {
        "EMBEDDED_UOM",
        "CRITERIA_FORMAT",
        "CONDITION_FORMAT",
        "SPECIAL_CHAR",
        "MULTI_SPACE",
        "DATE_FORMAT_MIX",
        "TIMESTAMP_PRECISION",
    }.issubset(issue_types)
    assert next(issue for issue in issues if issue["issue"] == "EMBEDDED_UOM")[
        "request_ids"
    ] == ["r-1"]


# ============================================================================
#   Pure helpers
# ============================================================================
class TestHelperFunctions:
    @pytest.mark.parametrize("value", [0, 1, -1, 10**6])
    def test_is_strict_int_accepts_python_int(self, value):
        assert _is_strict_int(value) is True

    @pytest.mark.parametrize("value", [True, False, 1.0, 1.5, "1", None])
    def test_is_strict_int_rejects_non_integer_values(self, value):
        assert _is_strict_int(value) is False

    def test_is_strict_int_accepts_integer_like_scalar(self):
        numpy = pytest.importorskip("numpy")
        assert _is_strict_int(numpy.int64(3)) is True

    def test_coerce_strict_int_returns_integer(self):
        assert _coerce_strict_int(12, field_name="count") == 12

    @pytest.mark.parametrize("value", [None, True, 1.5, "2", [], {}])
    def test_coerce_strict_int_rejects_invalid_values(self, value):
        with pytest.raises(CheckExecutionError, match="expected integer"):
            _coerce_strict_int(value, field_name="count")

    def test_extract_single_row_returns_tuple(self):
        assert _extract_single_row(_Cursor([(1, 2)]), 2) == (1, 2)

    @pytest.mark.parametrize("cursor", [None, object()])
    def test_extract_single_row_rejects_invalid_cursor(self, cursor):
        with pytest.raises(CheckExecutionError, match="fetchall"):
            _extract_single_row(cursor, 1)

    def test_extract_single_row_rejects_empty_results(self):
        with pytest.raises(CheckExecutionError, match="no rows"):
            _extract_single_row(_Cursor([]), 1)

    def test_extract_single_row_rejects_multiple_rows(self):
        with pytest.raises(CheckExecutionError, match="returned 2 rows"):
            _extract_single_row(_Cursor([(1,), (2,)]), 1)

    @pytest.mark.parametrize("row", ["abc", b"abc", bytearray(b"abc"), 1, None])
    def test_extract_single_row_rejects_non_sequence_row(self, row):
        with pytest.raises(CheckExecutionError, match="not a value sequence"):
            _extract_single_row(_Cursor([row]), 1)

    def test_extract_single_row_rejects_wrong_column_count(self):
        with pytest.raises(CheckExecutionError, match="returned 1 columns; expected 2"):
            _extract_single_row(_Cursor([(1,)]), 2)


class TestNormalizeColumns:
    def test_none_means_all_columns(self):
        assert _normalize_columns(None) is None

    @pytest.mark.parametrize("columns", [["a", "b"], ("a", "b")])
    def test_sequence_becomes_tuple_preserving_order(self, columns):
        assert _normalize_columns(columns) == ("a", "b")

    @pytest.mark.parametrize("columns", ["abc", b"abc", {"a", "b"}, 5])
    def test_rejects_non_sequence_inputs(self, columns):
        # A bare string must never be split into per-character column names.
        with pytest.raises(CheckConfigurationError, match="sequence of column names"):
            _normalize_columns(columns)  # type: ignore[arg-type]

    @pytest.mark.parametrize("columns", [[], ()])
    def test_rejects_empty_sequence_instead_of_meaning_all(self, columns):
        with pytest.raises(CheckConfigurationError, match="at least one name"):
            _normalize_columns(columns)

    def test_rejects_duplicates(self):
        with pytest.raises(CheckConfigurationError, match=r"Duplicate columns.*'a'"):
            _normalize_columns(["a", "b", "a"])


class TestSummarizeNames:
    def test_lists_all_names_within_limit(self):
        assert _summarize_names(["a", "b"]) == "'a', 'b'"

    def test_truncates_beyond_limit_with_remainder_count(self):
        names = [f"c{i}" for i in range(8)]
        assert _summarize_names(names, limit=5) == (
            "'c0', 'c1', 'c2', 'c3', 'c4' and 3 more"
        )

    def test_exact_limit_has_no_remainder_suffix(self):
        assert "more" not in _summarize_names(["a", "b", "c"], limit=3)


# ============================================================================
#   Construction
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = PatternAnomalyCheck(columns=["code"])
        assert check.name == "pattern_compliance_check"
        assert check.severity == Severity.WARNING
        assert check.columns == ("code",)
        assert check.pattern is None
        assert check.check_whitespace is True
        assert check.check_special_chars is False
        assert check.check_embedded_uom is False
        assert check.audit_date_formats is False
        assert check.max_anomaly_ratio == 0.0

    def test_audits_all_columns_when_columns_omitted(self):
        assert PatternAnomalyCheck().columns is None

    def test_columns_are_normalized_to_tuple(self):
        assert PatternAnomalyCheck(columns=["a", "b"]).columns == ("a", "b")

    def test_custom_name_and_severity(self, severity):
        check = PatternAnomalyCheck(
            name="custom_pattern_check",
            severity=severity,
            columns=["code"],
        )
        assert (check.name, check.severity) == ("custom_pattern_check", severity)

    def test_accepts_regex_only_configuration(self):
        check = PatternAnomalyCheck(
            columns=["code"],
            pattern=r"^[A-Z]+$",
            check_whitespace=False,
        )
        assert check.pattern == r"^[A-Z]+$"

    def test_accepts_structural_only_configuration(self):
        check = PatternAnomalyCheck(
            columns=["code"], pattern=None, check_whitespace=True
        )
        assert check.pattern is None

    def test_rejects_bare_string_columns(self):
        with pytest.raises(CheckConfigurationError, match="sequence of column names"):
            PatternAnomalyCheck(columns="code")  # type: ignore[arg-type]

    def test_rejects_empty_columns(self):
        with pytest.raises(CheckConfigurationError, match="at least one name"):
            PatternAnomalyCheck(columns=[])

    def test_rejects_duplicate_columns(self):
        with pytest.raises(CheckConfigurationError, match="Duplicate columns"):
            PatternAnomalyCheck(columns=["code", "code"])

    def test_rejects_non_string_column_entry(self):
        with pytest.raises(CheckConfigurationError, match="must be a string"):
            PatternAnomalyCheck(columns=[123])  # type: ignore[list-item]

    def test_rejects_unsafe_column_identifier(self):
        with pytest.raises(CheckConfigurationError):
            PatternAnomalyCheck(columns=['bad"column'])

    def test_accepts_non_identifier_column_labels(self):
        # ColumnName permits external labels such as "Customer ID".
        check = PatternAnomalyCheck(columns=["Customer ID"])
        assert check.columns == ("Customer ID",)

    def test_rejects_non_string_pattern(self):
        with pytest.raises(CheckConfigurationError, match="Pattern must be a string"):
            PatternAnomalyCheck(columns=["code"], pattern=123)  # type: ignore[arg-type]

    def test_rejects_invalid_regex_pattern(self):
        with pytest.raises(CheckConfigurationError, match="Invalid regex pattern"):
            PatternAnomalyCheck(columns=["code"], pattern="[")

    def test_empty_pattern_is_inactive(self):
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            PatternAnomalyCheck(
                columns=["code"],
                pattern="   ",
                check_whitespace=False,
            )

    def test_rejects_configuration_without_active_rules(self):
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            PatternAnomalyCheck(
                columns=["code"],
                pattern=None,
                check_whitespace=False,
                check_special_chars=False,
                check_embedded_uom=False,
                audit_date_formats=False,
            )

    def test_rules_are_validated_in_all_columns_mode_too(self):
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            PatternAnomalyCheck(columns=None, pattern=None, check_whitespace=False)

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 1.0])
    def test_accepts_valid_anomaly_ratio(self, ratio):
        check = PatternAnomalyCheck(columns=["code"], max_anomaly_ratio=ratio)
        assert check.max_anomaly_ratio == ratio

    @pytest.mark.parametrize("ratio", [-0.01, 1.01])
    def test_rejects_out_of_range_anomaly_ratio(self, ratio):
        with pytest.raises(CheckConfigurationError, match="between 0.0 and 1.0"):
            PatternAnomalyCheck(columns=["code"], max_anomaly_ratio=ratio)

    @pytest.mark.parametrize(
        "ratio",
        ["0.1", None, True, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_anomaly_ratio(self, ratio):
        with pytest.raises(CheckConfigurationError):
            PatternAnomalyCheck(
                columns=["code"],
                max_anomaly_ratio=ratio,  # type: ignore[arg-type]
            )


# ============================================================================
#   Spec contract
# ============================================================================
class TestSpecContract:
    def test_columns_default_to_none_meaning_all(self):
        assert _spec(columns=None).columns is None

    def test_columns_are_frozen_tuple(self):
        assert _spec(columns=["a", "b"]).columns == ("a", "b")

    def test_rejects_legacy_single_column_key(self):
        # extra="forbid" turns a stale `column:` config into a parse-time error.
        with pytest.raises(ValidationError):
            DataPatternAnomalyCheckSpec(
                type="data_pattern_anomaly",
                name="legacy",
                column="code",  # type: ignore[call-arg]
                pattern=r"^[A-Z]+$",
            )

    def test_rejects_empty_columns(self):
        with pytest.raises(ValidationError):
            _spec(columns=[])

    def test_rejects_duplicate_columns(self):
        with pytest.raises(ValidationError, match="Duplicate columns"):
            _spec(columns=["a", "a"])

    def test_rejects_spec_without_active_rules(self):
        with pytest.raises(ValidationError):
            _spec(columns=None, pattern=None, check_whitespace=False)

    def test_domain_rules_must_be_selected_without_generic_options(self):
        with pytest.raises(ValidationError, match="cannot be combined"):
            _spec(check_domain_rules=True)


# ============================================================================
#   from_spec
# ============================================================================
class TestFromSpec:
    def test_defaults_to_warning_severity(self):
        assert _spec().severity is Severity.WARNING

    def test_builds_check_from_spec(self):
        spec = _spec()
        check = PatternAnomalyCheck.from_spec(spec)
        assert check.name == "pattern_spec_check"
        assert check.severity is Severity.WARNING
        assert check.columns == ("code",)
        assert check.pattern == r"^[A-Z]{3}$"
        assert check.check_whitespace is True
        assert check.max_anomaly_ratio == 0.1

    def test_spec_without_columns_builds_all_columns_check(self):
        check = PatternAnomalyCheck.from_spec(_spec(columns=None))
        assert check.columns is None

    def test_propagates_severity(self):
        check = PatternAnomalyCheck.from_spec(_spec(severity=Severity.WARNING))
        assert check.severity is Severity.WARNING

    def test_rejects_non_pattern_spec(self):
        plugin = PluginCheckSpec(type="custom", name="plugin")
        with pytest.raises(TypeError, match="expects DataPatternAnomalyCheckSpec"):
            PatternAnomalyCheck.from_spec(plugin)

    def test_rejects_unexpected_runtime_dependencies(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            PatternAnomalyCheck.from_spec(_spec(), extra_dep=object())

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "data_pattern_anomaly",
                "name": "pattern_from_dict",
                "columns": ["sku", "Customer ID"],
                "pattern": r"^[A-Z0-9]+$",
                "check_whitespace": False,
                "max_anomaly_ratio": 0.2,
            }
        )
        assert isinstance(spec, DataPatternAnomalyCheckSpec)
        check = PatternAnomalyCheck.from_spec(spec)
        assert check.columns == ("sku", "Customer ID")
        assert check.max_anomaly_ratio == 0.2

    def test_dict_without_columns_audits_everything(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {"type": "data_pattern_anomaly", "name": "audit_everything"}
        )
        assert PatternAnomalyCheck.from_spec(spec).columns is None


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    def test_passes_when_valid_and_column_exists(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        assert make_check().pre_check(duckdb_ctx(con)) is None

    def test_missing_column_raises_validation_error(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS other")
        with pytest.raises(CheckValidationError, match="do not exist"):
            make_check().pre_check(duckdb_ctx(con))

    def test_reports_only_the_missing_subset_of_explicit_columns(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check(columns=("code", "ghost"))
        with pytest.raises(CheckValidationError) as excinfo:
            check.pre_check(duckdb_ctx(con))
        assert "'ghost'" in str(excinfo.value)

    def test_all_columns_mode_needs_no_column_names_up_front(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS anything, 'XYZ' AS goes")
        assert make_check(columns=None).pre_check(duckdb_ctx(con)) is None

    def test_unsafe_mutated_column_is_rejected(self, con, make_check):
        create_view(con, 'SELECT \'ABC\' AS "bad""column"')
        check = make_check()
        check.columns = ('bad"column',)
        with pytest.raises(CheckConfigurationError):
            check.pre_check(duckdb_ctx(con))

    def test_mutated_invalid_regex_is_rejected(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        check.pattern = "["
        with pytest.raises(CheckConfigurationError, match="Invalid regex"):
            check.pre_check(duckdb_ctx(con))

    def test_mutated_configuration_without_active_rules_is_rejected(
        self, con, make_check
    ):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        check.pattern = None
        check.check_whitespace = False
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            check.pre_check(duckdb_ctx(con))


# ============================================================================
#   run_check — single / explicit column
# ============================================================================
class TestRunCheck:
    def test_detects_regex_mismatches(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('AB1'), ('XYZ')) AS t(code)")
        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert metrics["audited_records"] == 3
        assert metrics["anomalous_records"] == 1
        assert metrics["violation_counts"] == {"regex_mismatch_count": 1}

    def test_passes_when_all_values_match_regex(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('XYZ')) AS t(code)")
        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["anomalous_records"] == 0
        assert metrics["anomaly_ratio"] == 0.0

    def test_regex_mismatch_excludes_null_values(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ABC'), (NULL::VARCHAR), ('AB1')) AS t(code)",
        )
        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert reason is ReasonCode.PATTERN_ANOMALIES_FOUND
        assert metrics["audited_records"] == 2
        assert metrics["anomalous_records"] == 1

    def test_detects_multiple_spaces(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('two  spaces'), ('clean')) AS t(code)")
        check = make_check(pattern=None, check_whitespace=True)
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["violation_counts"].get("multi_spacing_count") == 1

    def test_detects_surrounding_whitespace(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES (' padded '), ('clean')) AS t(code)")
        check = make_check(pattern=None, check_whitespace=True)
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["violation_counts"].get("surrounding_whitespace_count") == 1

    def test_detects_special_characters(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('abc@'), ('clean')) AS t(code)")
        check = make_check(
            pattern=None, check_whitespace=False, check_special_chars=True
        )
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["violation_counts"].get("unexpected_special_chars") == 1

    def test_detects_embedded_units_of_measure(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('12 kg'), ('clean')) AS t(code)")
        check = make_check(
            pattern=None, check_whitespace=False, check_embedded_uom=True
        )
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["violation_counts"].get("embedded_uom_count", 0) >= 1

    def test_detects_non_conforming_date_formats(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('31/01/2025'), ('2025-01-31')) AS t(code)",
        )
        check = make_check(
            pattern=None,
            check_whitespace=False,
            audit_date_formats=True,
        )
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["violation_counts"].get("non_conforming_date_count") == 1

    def test_combines_regex_and_structural_rules(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('AB 1')) AS t(code)")
        check = make_check(check_whitespace=True)
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert "regex_mismatch_count" in metrics["violation_counts"]
        assert metrics["anomalous_records"] == 1

    def test_overlapping_rule_counts_are_distinct_from_anomalous_records(
        self, con, make_check
    ):
        create_view(con, "SELECT ' AB1 ' AS code")
        check = make_check(check_whitespace=True)
        status, _, _, metrics = check.run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["anomalous_records"] == 1
        assert metrics["total_violations"] >= 2

    def test_passes_when_anomaly_ratio_equals_threshold(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('AB1')) AS t(code)")
        check = make_check(max_anomaly_ratio=0.5)
        status, reason, _, metrics = check.run_check(duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["anomaly_ratio"] == pytest.approx(0.5)

    def test_fails_when_anomaly_ratio_exceeds_threshold(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('AB1')) AS t(code)")
        check = make_check(max_anomaly_ratio=0.4)
        status, reason, _, metrics = check.run_check(duckdb_ctx(con))
        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert metrics["failing_columns"] == ["code"]

    def test_zero_non_null_records_passes(self, con, make_check):
        create_view(con, "SELECT NULL::VARCHAR AS code WHERE false")
        status, reason, message, metrics = make_check().run_check(duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "no non-null values" in message
        assert metrics["audited_records"] == 0
        assert metrics["anomalous_records"] == 0
        assert metrics["anomaly_ratio"] == 0.0

    def test_all_null_records_passes_with_zero_audited_records(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES (NULL::VARCHAR), (NULL::VARCHAR)) AS t(code)",
        )
        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["audited_records"] == 0
        assert metrics["anomalous_records"] == 0

    def test_metrics_have_consistent_shape(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        _, _, _, metrics = make_check().run_check(duckdb_ctx(con))
        assert set(metrics) == {
            "columns_scanned",
            "columns_audited",
            "columns_skipped_all_null",
            "audited_records",
            "anomalous_records",
            "anomaly_ratio",
            "max_anomaly_ratio",
            "total_violations",
            "violation_counts",
            "failing_columns",
            "column_results",
        }

    def test_explicit_subset_ignores_unlisted_dirty_columns(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ABC', ' dirty')) AS t(code, notes)",
        )
        status, _, _, metrics = make_check(columns=("code",)).run_check(duckdb_ctx(con))
        assert status is CheckStatus.PASSED
        assert metrics["columns_scanned"] == 1

    def test_explicit_columns_skip_catalog_round_trip(self, con, make_check):
        # With a mocked engine, a catalog query would receive the canned aggregate row.
        # Explicit columns were validated in pre_check, so run_check must not repeat it.
        create_view(con, "SELECT 'ABC' AS code")
        (_, _, _, _), queries = _run_with_rows(make_check(), duckdb_ctx(con), (1, 0, 0))
        assert len(queries) == 1


# ============================================================================
#   run_check — all-columns mode (real DuckDB)
# ============================================================================
class TestAllColumnsMode:
    def test_scans_every_column_and_names_the_failing_one(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ok', ' dirty', 'ok')) AS t(a, b, c)",
        )
        status, reason, message, metrics = make_check(
            columns=None, **_WS_ONLY
        ).run_check(duckdb_ctx(con))
        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert metrics["columns_scanned"] == 3
        assert metrics["columns_audited"] == 3
        assert metrics["failing_columns"] == ["b"]
        assert "'b'" in message

    def test_passes_when_every_column_is_clean(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ok', 'fine')) AS t(a, b)")
        status, reason, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["failing_columns"] == []
        assert metrics["column_results"] == {}

    def test_ratio_is_judged_per_column_not_pooled(self, con, make_check):
        # a: 1/4 anomalous (0.25), b: 2/4 anomalous (0.50). Pooled = 3/8 = 0.375, which
        # would wrongly pass a 0.4 threshold and hide column b's real problem.
        create_view(
            con,
            """
            SELECT * FROM (VALUES
                ('ok',   'ok'),
                ('ok',   'ok'),
                ('ok',   ' pad'),
                (' pad', ' pad')
            ) AS t(a, b)
            """,
        )
        status, _, _, metrics = make_check(
            columns=None, max_anomaly_ratio=0.4, **_WS_ONLY
        ).run_check(duckdb_ctx(con))
        assert status is CheckStatus.FAILED
        assert metrics["failing_columns"] == ["b"]
        assert metrics["anomaly_ratio"] == pytest.approx(0.5)

    def test_column_under_threshold_is_reported_but_not_failing(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ok'), (' pad'), ('ok'), ('ok')) AS t(a)",
        )
        status, _, _, metrics = make_check(
            columns=None, max_anomaly_ratio=0.3, **_WS_ONLY
        ).run_check(duckdb_ctx(con))
        assert status is CheckStatus.PASSED
        assert metrics["failing_columns"] == []
        assert metrics["column_results"]["a"]["anomalous_records"] == 1

    def test_anomaly_ratio_metric_is_the_worst_column(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ok', ' pad'), ('ok', 'ok')) AS t(a, b)",
        )
        _, _, _, metrics = make_check(
            columns=None, max_anomaly_ratio=1.0, **_WS_ONLY
        ).run_check(duckdb_ctx(con))
        assert metrics["anomaly_ratio"] == pytest.approx(0.5)

    def test_all_null_columns_are_skipped_not_failed(self, con, make_check):
        create_view(
            con,
            """
            SELECT * FROM (VALUES
                ('ok',   NULL::VARCHAR),
                ('fine', NULL::VARCHAR)
            ) AS t(a, b)
            """,
        )
        status, reason, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["columns_scanned"] == 2
        assert metrics["columns_audited"] == 1
        assert metrics["columns_skipped_all_null"] == 1

    def test_dataset_with_only_null_columns_passes_with_skip_message(
        self, con, make_check
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (NULL::VARCHAR, NULL::VARCHAR)) AS t(a, b)",
        )
        status, reason, message, metrics = make_check(
            columns=None, **_WS_ONLY
        ).run_check(duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "no non-null values" in message
        assert metrics["columns_audited"] == 0
        assert metrics["audited_records"] == 0
        assert metrics["anomaly_ratio"] == 0.0

    def test_aggregates_cell_counts_and_violations_across_columns(
        self, con, make_check
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (' x', 'y '), ('ok', 'ok')) AS t(x, y)",
        )
        _, _, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert metrics["audited_records"] == 4
        assert metrics["anomalous_records"] == 2
        assert metrics["violation_counts"].get("surrounding_whitespace_count") == 2
        assert metrics["total_violations"] >= 2

    def test_column_results_only_include_columns_with_anomalies(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ok', ' dirty')) AS t(clean, messy)",
        )
        _, _, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert set(metrics["column_results"]) == {"messy"}
        assert metrics["column_results"]["messy"]["audited_records"] == 1
        assert metrics["column_results"]["messy"]["anomalous_records"] == 1

    def test_non_identifier_column_labels_are_supported(self, con, make_check):
        # Real column names cannot double as SQL aliases; positional aliases make this safe.
        create_view(
            con,
            "SELECT * FROM (VALUES (' x', 'ok')) AS t(\"Customer ID\", code)",
        )
        _, _, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert metrics["failing_columns"] == ["Customer ID"]

    def test_non_string_columns_are_cast_and_audited(self, con, make_check):
        create_view(con, "SELECT 1 AS n, DATE '2025-01-31' AS d, 'ok' AS s")
        status, _, _, metrics = make_check(columns=None, **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert status is CheckStatus.PASSED
        assert metrics["columns_audited"] == 3

    def test_explicit_columns_win_over_catalog_discovery(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ok', ' dirty')) AS t(a, b)",
        )
        status, _, _, metrics = make_check(columns=("a",), **_WS_ONLY).run_check(
            duckdb_ctx(con)
        )
        assert status is CheckStatus.PASSED
        assert metrics["columns_scanned"] == 1


# ============================================================================
#   run_check — SQL shape, batching, and malformed driver results
# ============================================================================
class TestQueryShapeAndBatching:
    def test_generates_single_aggregate_query(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check(check_whitespace=True)
        (_, _, _, _), queries = _run_with_rows(
            check,
            duckdb_ctx(con),
            (1, 0, 0, 0, 0),
        )
        assert len(queries) == 1
        assert queries[0].lstrip().upper().startswith("SELECT")
        assert "FROM" in queries[0].upper()

    def test_uses_quoted_column_identifier(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code_value")
        check = make_check(columns=("code_value",))
        (_, _, _, _), queries = _run_with_rows(
            check,
            duckdb_ctx(con),
            (1, 0, 0),
        )
        assert '"code_value"' in queries[0]

    def test_all_columns_share_one_query_with_positional_aliases(
        self, con, make_check, monkeypatch
    ):
        create_view(con, "SELECT 'ABC' AS code")
        _patch_catalog(monkeypatch, ["a", "Customer ID"])
        check = make_check(columns=None, **_WS_ONLY)
        (_, _, _, metrics), queries = _run_with_rows(
            check,
            duckdb_ctx(con),
            (1, 0, 0, 0, 1, 0, 0, 0),
        )
        assert len(queries) == 1
        query = queries[0]
        assert '"Customer ID"' in query
        assert "c0_audited_records" in query
        assert "c1_audited_records" in query
        # The label may appear as an expression, never as an alias.
        assert 'AS "Customer ID"' not in query
        assert metrics["columns_scanned"] == 2

    def test_columns_are_batched_into_bounded_queries(
        self, con, make_check, monkeypatch
    ):
        create_view(con, "SELECT 'ABC' AS code")
        _patch_catalog(monkeypatch, ["a", "b", "c", "d"])
        monkeypatch.setattr(f"{_CHECK_MODULE}._MAX_COLUMNS_PER_QUERY", 2)
        check = make_check(columns=None)  # regex only -> block width 3
        (_, _, _, metrics), queries = _run_with_rows(
            check,
            duckdb_ctx(con),
            (1, 0, 0, 1, 0, 0),  # same two-column row is served to each batch
        )
        assert len(queries) == 2
        assert metrics["columns_scanned"] == 4

    def test_batched_queries_only_reference_their_own_columns(
        self, con, make_check, monkeypatch
    ):
        create_view(con, "SELECT 'ABC' AS code")
        _patch_catalog(monkeypatch, ["a", "b", "c", "d"])
        monkeypatch.setattr(f"{_CHECK_MODULE}._MAX_COLUMNS_PER_QUERY", 2)
        _, queries = _run_with_rows(
            make_check(columns=None),
            duckdb_ctx(con),
            (1, 0, 0, 1, 0, 0),
        )
        assert '"a"' in queries[0] and '"b"' in queries[0]
        assert '"c"' not in queries[0]
        assert '"c"' in queries[1] and '"d"' in queries[1]

    def test_rejects_row_width_that_does_not_match_column_count(
        self, con, make_check, monkeypatch
    ):
        create_view(con, "SELECT 'ABC' AS code")
        _patch_catalog(monkeypatch, ["a", "b"])
        with pytest.raises(CheckExecutionError, match="expected 6"):
            _run_with_rows(make_check(columns=None), duckdb_ctx(con), (1, 0, 0))

    def test_invalid_count_error_names_the_offending_column(
        self, con, make_check, monkeypatch
    ):
        create_view(con, "SELECT 'ABC' AS code")
        _patch_catalog(monkeypatch, ["a", "b"])
        # Column b reports 5 violating rows out of 1 audited.
        with pytest.raises(CheckExecutionError, match="column 'b'"):
            _run_with_rows(
                make_check(columns=None),
                duckdb_ctx(con),
                (1, 0, 0, 1, 5, 0),
            )

    def test_rejects_invalid_audited_record_count(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        with pytest.raises(CheckExecutionError):
            _run_with_rows(check, duckdb_ctx(con), (-1, 0, 0))

    @pytest.mark.parametrize("bad_count", [-1, 2, True, 1.5, None])
    def test_rejects_invalid_violation_counts(self, con, make_check, bad_count):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        with pytest.raises(CheckExecutionError):
            _run_with_rows(check, duckdb_ctx(con), (1, bad_count, 0))

    @pytest.mark.parametrize("bad_count", [-1, 2, True, 1.5, None])
    def test_rejects_invalid_anomalous_record_count(self, con, make_check, bad_count):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        with pytest.raises(CheckExecutionError):
            _run_with_rows(check, duckdb_ctx(con), (1, 0, bad_count))

    def test_rejects_malformed_query_result(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        proxy = MockConnection(rows=[])
        context = replace(duckdb_ctx(con), engine=proxy)
        with pytest.raises(CheckExecutionError):
            make_check().run_check(context)

    def test_propagates_check_execution_error(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        proxy = MockConnection(run_error=CheckExecutionError("database unavailable"))
        context = replace(duckdb_ctx(con), engine=proxy)
        with pytest.raises(CheckExecutionError):
            make_check().run_check(context)

    def test_wraps_unexpected_sql_execution_error(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        proxy = MockConnection(run_error=RuntimeError("driver failure"))
        context = replace(duckdb_ctx(con), engine=proxy)
        with pytest.raises(CheckExecutionError):
            make_check().run_check(context)

    def test_rejects_no_active_conditions_after_mutation(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        check.pattern = None
        check.check_whitespace = False
        with pytest.raises(CheckConfigurationError):
            check.run_check(duckdb_ctx(con))


# ============================================================================
#   evaluate lifecycle, telemetry, and severity/exit behavior
# ============================================================================
class TestEvaluateOutcomes:
    def test_pass_outcome(self, con, make_check, severity):
        create_view(con, "SELECT 'ABC' AS code")
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "pattern_audit_check"
        assert result.check_type == "PatternAnomalyCheck"
        assert result.severity is severity

    def test_fail_outcome_on_pattern_anomalies(self, con, make_check):
        create_view(con, "SELECT 'AB1' AS code")
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

    def test_all_columns_fail_outcome(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ok', ' dirty')) AS t(a, b)")
        result = make_check(columns=None, **_WS_ONLY).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert result.metrics["failing_columns"] == ["b"]

    def test_missing_column_maps_to_failed_column_missing(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS other")
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_invalid_configuration_maps_to_error_configuration_invalid(
        self, con, make_check
    ):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
        check.max_anomaly_ratio = -0.1
        result = check.evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    @pytest.mark.parametrize("columns", [("code",), None])
    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con, make_check, columns
    ):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check(columns=columns)
        raw_metrics = check.run_check(duckdb_ctx(con))[3]
        assert not set(raw_metrics) & RESERVED_METRIC_KEYS
        assert not set(raw_metrics) & DIAGNOSTIC_KEYS

        result = check.evaluate(duckdb_ctx(con))
        assert set(result.metrics["stage_timings_ms"]) == {
            "pre_check",
            "run_check",
            "post_check",
        }
        assert CheckResult.model_validate_json(result.model_dump_json()) == result

    def test_nested_column_metrics_survive_json_roundtrip(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ok', ' dirty')) AS t(a, b)")
        result = make_check(columns=None, **_WS_ONLY).evaluate(duckdb_ctx(con))
        restored = CheckResult.model_validate_json(result.model_dump_json())
        assert restored.metrics["column_results"]["b"]["anomalous_records"] == 1

    @pytest.mark.parametrize("sev", list(Severity))
    @pytest.mark.parametrize("columns", [["code"], None])
    def test_pattern_failure_blocks_only_when_critical(self, con, sev, columns):
        create_view(con, "SELECT 'AB1' AS code")
        result = PatternAnomalyCheck(
            severity=sev,
            columns=columns,
            pattern=r"^[A-Z]{3}$",
        ).evaluate(duckdb_ctx(con))
        blocking = sev is Severity.CRITICAL
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )


# ============================================================================
#   Real DuckDB integration
# ============================================================================
class TestAgainstRealDuckDB:
    def test_regex_compliance_against_real_duckdb(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('XYZ'), ('A12')) AS t(code)")
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert result.metrics["anomalous_records"] == 1

    def test_whitespace_detection_against_real_duckdb(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('clean'), (' padded ')) AS t(code)")
        result = make_check(
            pattern=None,
            check_whitespace=True,
        ).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

    def test_special_character_detection_against_real_duckdb(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('clean'), ('abc@')) AS t(code)")
        result = make_check(
            pattern=None,
            check_whitespace=False,
            check_special_chars=True,
        ).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

    def test_embedded_uom_detection_against_real_duckdb(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('12 kg'), ('plain')) AS t(code)")
        result = make_check(
            pattern=None,
            check_whitespace=False,
            check_embedded_uom=True,
        ).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

    def test_date_format_validation_against_real_duckdb(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES ('01/31/2025'), ('2025-01-31')) AS t(code)",
        )
        result = make_check(
            pattern=None,
            check_whitespace=False,
            audit_date_formats=True,
        ).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

    def test_null_values_are_excluded_from_audit_against_real_duckdb(
        self, con, make_check
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES ('ABC'), (NULL::VARCHAR), ('AB1')) AS t(code)",
        )
        result = make_check().evaluate(duckdb_ctx(con))
        assert result.metrics["audited_records"] == 2
        assert result.metrics["anomalous_records"] == 1

    def test_anomaly_ratio_threshold_against_real_duckdb(self, con, make_check):
        create_view(con, "SELECT * FROM (VALUES ('ABC'), ('AB1')) AS t(code)")
        result = make_check(max_anomaly_ratio=0.5).evaluate(duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_empty_non_null_population_against_real_duckdb(self, con, make_check):
        create_view(
            con,
            "SELECT * FROM (VALUES (NULL::VARCHAR), (NULL::VARCHAR)) AS t(code)",
        )
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["audited_records"] == 0

    def test_spec_without_columns_audits_whole_dataset_end_to_end(self, con):
        create_view(
            con,
            """
            SELECT * FROM (VALUES
                ('ok',  'fine',   'AB'),
                ('ok2', ' dirty', 'CD')
            ) AS t(sku, notes, region)
            """,
        )
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "data_pattern_anomaly",
                "name": "whole_dataset_patterns",
                "check_whitespace": True,
            }
        )
        result = PatternAnomalyCheck.from_spec(spec).evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert result.metrics["columns_scanned"] == 3
        assert result.metrics["failing_columns"] == ["notes"]

    def test_domain_rules_use_shared_approved_relation(self, con):
        create_view(
            con,
            """
            SELECT * FROM (VALUES
                ('r-1', 'Test A', 'Part 1', 'm g', '12 mg/ml', '≥ 10 %',
                 '2 / 3 and 1/2', 'North–Plant', '2025-01-01', '2025-01-01 12:00:00'),
                ('r-2', 'Test A', 'Part 1', 'm g', 'plain', '>= 10%',
                 '1/2', 'North-Plant', '2025-01-02 12:00:00', '2025-01-02 12:00:00')
            ) AS t(request_id, test_item, test_item_component, uom, recorded_value,
                   acceptance_criteria, condition, manufacturing_site_name,
                   created_on, approved_on)
            """,
        )
        con.execute(
            "CREATE TABLE approved_units AS "
            "SELECT 'Test A' AS test_item, 'Part 1' AS test_item_component, "
            "'mg' AS uom"
        )
        con.execute(
            "CREATE TABLE configured_units AS "
            "SELECT 'Test A' AS test_item, 'Part 1' AS test_item_component, "
            "'g' AS uom"
        )
        check = PatternAnomalyCheck(
            columns=None,
            pattern=None,
            check_domain_rules=True,
            uom_comparison_table="configured_units",
            check_whitespace=False,
            check_special_chars=False,
        )

        context = replace(duckdb_ctx(con), approved_relation="approved_units")
        result = check.evaluate(context)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert result.metrics["baseline_check_status"] == {"uom_comparison": "ran"}
        assert "UOM_FORMAT_VARIANT" in result.metrics["issue_counts"]
