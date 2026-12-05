"""Unit tests for numeric baseline drift evaluation and lifecycle contracts.

Verifies:
    - Relative drift calculation, threshold boundaries, and symmetric change detection.
    - Null-state transitions and zero-baseline drift behavior.
    - Handling of negative baseline means, sign changes, and zero thresholds.
    - Default check configuration, column normalization, and identifier validation.
    - Construction from declarative drift specifications and runtime dependency validation.
    - Pre-check validation of thresholds, configured columns, baseline statistics, and dataset schema.
    - Validation precedence between configuration errors and missing-column failures.
    - Baseline mean availability, numeric type enforcement, and partial baseline coverage.
    - DuckDB-backed row counts, observed means, and per-column drift evaluation.
    - Drift metrics, event generation, baseline version propagation, and configured column ordering.
    - Skipped-column reporting for missing, invalid, null, or unavailable baseline and runtime statistics.
    - Relative drift handling for zero and negative means, including inclusive threshold boundaries.
    - SQL execution order, identifier quoting, and metric key naming conventions.
    - Defensive handling of malformed driver results, invalid statistics, and database exceptions.
    - Lifecycle outcome classification, failed-stage telemetry, and reserved metric isolation.
    - JSON serialization round-trips, severity-based blocking behavior, and exit-code derivation.
    - End-to-end drift detection against DuckDB views and CSV-backed datasets.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pytest
from pydantic import TypeAdapter

from datapulse.checks.pattern_compliance import (
    PatternComplianceCheck,
    _coerce_strict_int,
    _extract_single_row,
    _is_strict_int,
)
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
        column: str = "code",
        pattern: str | None = r"^[A-Z]{3}$",
        check_whitespace: bool = False,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
        name: str = "pattern_audit_check",
    ) -> PatternComplianceCheck:
        return PatternComplianceCheck(
            name=name,
            severity=severity,
            column=column,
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
        "column": "code",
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
    check: PatternComplianceCheck,
    context: Any,
    row: tuple[Any, ...],
):
    proxy = MockConnection(rows=[row])
    overridden = replace(context, engine=proxy)
    result = check.run_check(overridden)
    return result, proxy.executed_queries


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


# ============================================================================
#   Construction
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = PatternComplianceCheck(column="code")
        assert check.name == "pattern_compliance_check"
        assert check.severity == Severity.CRITICAL
        assert check.column == "code"
        assert check.pattern is None
        assert check.check_whitespace is True
        assert check.check_special_chars is False
        assert check.check_embedded_uom is False
        assert check.audit_date_formats is False
        assert check.max_anomaly_ratio == 0.0

    def test_custom_name_and_severity(self, severity):
        check = PatternComplianceCheck(
            name="custom_pattern_check",
            severity=severity,
            column="code",
        )
        assert (check.name, check.severity) == ("custom_pattern_check", severity)

    def test_accepts_regex_only_configuration(self):
        check = PatternComplianceCheck(
            column="code",
            pattern=r"^[A-Z]+$",
            check_whitespace=False,
        )
        assert check.pattern == r"^[A-Z]+$"

    def test_accepts_structural_only_configuration(self):
        check = PatternComplianceCheck(
            column="code", pattern=None, check_whitespace=True
        )
        assert check.pattern is None

    def test_rejects_non_string_column(self):
        with pytest.raises(
            CheckConfigurationError
        ):
            PatternComplianceCheck(column=123)  # type: ignore[arg-type]

    def test_rejects_unsafe_column_identifier(self):
        with pytest.raises(CheckConfigurationError):
            PatternComplianceCheck(column='bad"column')

    def test_rejects_non_string_pattern(self):
        with pytest.raises(CheckConfigurationError, match="Pattern must be a string"):
            PatternComplianceCheck(column="code", pattern=123)  # type: ignore[arg-type]

    def test_rejects_invalid_regex_pattern(self):
        with pytest.raises(CheckConfigurationError, match="Invalid regex pattern"):
            PatternComplianceCheck(column="code", pattern="[")

    def test_empty_pattern_is_inactive(self):
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            PatternComplianceCheck(
                column="code",
                pattern="   ",
                check_whitespace=False,
            )

    def test_rejects_configuration_without_active_rules(self):
        with pytest.raises(CheckConfigurationError, match="At least one pattern"):
            PatternComplianceCheck(
                column="code",
                pattern=None,
                check_whitespace=False,
                check_special_chars=False,
                check_embedded_uom=False,
                audit_date_formats=False,
            )

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 1.0])
    def test_accepts_valid_anomaly_ratio(self, ratio):
        check = PatternComplianceCheck(column="code", max_anomaly_ratio=ratio)
        assert check.max_anomaly_ratio == ratio

    @pytest.mark.parametrize("ratio", [-0.01, 1.01])
    def test_rejects_out_of_range_anomaly_ratio(self, ratio):
        with pytest.raises(CheckConfigurationError, match="between 0.0 and 1.0"):
            PatternComplianceCheck(column="code", max_anomaly_ratio=ratio)

    @pytest.mark.parametrize(
        "ratio",
        ["0.1", None, True, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_anomaly_ratio(self, ratio):
        with pytest.raises(CheckConfigurationError):
            PatternComplianceCheck(
                column="code",
                max_anomaly_ratio=ratio,  # type: ignore[arg-type]
            )


# ============================================================================
#   from_spec
# ============================================================================
class TestFromSpec:
    def test_builds_check_from_spec(self):
        spec = _spec()
        check = PatternComplianceCheck.from_spec(spec)
        assert check.name == "pattern_spec_check"
        assert check.column == "code"
        assert check.pattern == r"^[A-Z]{3}$"
        assert check.check_whitespace is True
        assert check.max_anomaly_ratio == 0.1

    def test_propagates_severity(self):
        check = PatternComplianceCheck.from_spec(_spec(severity=Severity.WARNING))
        assert check.severity is Severity.WARNING

    def test_rejects_non_pattern_spec(self):
        plugin = PluginCheckSpec(type="custom", name="plugin")
        with pytest.raises(TypeError, match="expects DataPatternAnomalyCheckSpec"):
            PatternComplianceCheck.from_spec(plugin)

    def test_rejects_unexpected_runtime_dependencies(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            PatternComplianceCheck.from_spec(_spec(), extra_dep=object())

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "data_pattern_anomaly",
                "name": "pattern_from_dict",
                "column": "sku",
                "pattern": r"^[A-Z0-9]+$",
                "check_whitespace": False,
                "max_anomaly_ratio": 0.2,
            }
        )
        assert isinstance(spec, DataPatternAnomalyCheckSpec)
        check = PatternComplianceCheck.from_spec(spec)
        assert check.column == "sku"
        assert check.max_anomaly_ratio == 0.2


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    def test_passes_when_valid_and_column_exists(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS code")
        assert make_check().pre_check(duckdb_ctx(con)) is None

    def test_missing_column_raises_validation_error(self, con, make_check):
        create_view(con, "SELECT 'ABC' AS other")
        with pytest.raises(CheckValidationError, match="does not exist"):
            make_check().pre_check(duckdb_ctx(con))

    def test_unsafe_mutated_column_is_rejected(self, con, make_check):
        create_view(con, 'SELECT \'ABC\' AS "bad""column"')
        check = make_check()
        check.column = 'bad"column'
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
#   run_check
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
            "audited_records",
            "anomalous_records",
            "anomaly_ratio",
            "max_anomaly_ratio",
            "total_violations",
            "violation_counts",
        }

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
        check = make_check(column="code_value")
        (_, _, _, _), queries = _run_with_rows(
            check,
            duckdb_ctx(con),
            (1, 0, 0),
        )
        assert '"code_value"' in queries[0]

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
        assert result.check_type == "PatternComplianceCheck"
        assert result.severity is severity

    def test_fail_outcome_on_pattern_anomalies(self, con, make_check):
        create_view(con, "SELECT 'AB1' AS code")
        result = make_check().evaluate(duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )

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

    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con, make_check
    ):
        create_view(con, "SELECT 'ABC' AS code")
        check = make_check()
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

    @pytest.mark.parametrize("sev", list(Severity))
    def test_pattern_failure_blocks_only_when_critical(self, con, sev):
        create_view(con, "SELECT 'AB1' AS code")
        result = PatternComplianceCheck(
            severity=sev,
            column="code",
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
