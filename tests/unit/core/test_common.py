"""Unit tests for core domain types, enums, and serialization contracts.

Verifies:
    - Identifier validation and naming constraints.
    - ColumnName and UtcDatetime constrained type alias behavior.
    - UTC timezone awareness, normalization, and timestamp parsing.
    - CheckStatus, Severity, ExitCode, and ReasonCode enum definitions.
    - Numeric exit-code conversion and invalid input rejection.
    - StrEnum string and JSON serialization compatibility.
    - Downstream suite exit-code precedence and CLI integration.
    - Pydantic model validation and JSON round-trip compatibility.
    - Consistent enforcement of domain constraints in downstream consumers.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum
from typing import Annotated, get_args, get_origin

import pytest
from pydantic import AwareDatetime, BaseModel, TypeAdapter, ValidationError

from datapulse.core.common import (
    CheckStatus,
    ColumnName,
    ExitCode,
    Identifier,
    ReasonCode,
    Severity,
    UtcDatetime,
    exit_code_to_int,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class _IdentifierHolder(BaseModel):
    ident: Identifier


# ---------------------------------------------------------------------------
# Identifier constraint tests (via Pydantic TypeAdapter & model validation)
# ---------------------------------------------------------------------------
class TestIdentifierValidation:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("a", id="single_lowercase_letter"),
            pytest.param("Z", id="single_uppercase_letter"),
            pytest.param("_", id="single_underscore"),
            pytest.param("_private_key", id="leading_underscore_with_digits"),
            pytest.param("Check_Name_01", id="mixed_case_and_digits"),
            pytest.param("x" * 256, id="no_max_length_cap_enforced"),
        ],
    )
    def test_accepts_valid_identifiers(self, value: str) -> None:
        adapter = TypeAdapter(Identifier)
        assert adapter.validate_python(value) == value
        assert _IdentifierHolder(ident=value).ident == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("", id="empty_string"),
            pytest.param("1abc", id="leading_digit"),
            pytest.param("0", id="single_digit"),
            pytest.param("has-hyphen", id="hyphen_disallowed"),
            pytest.param("has space", id="whitespace_disallowed"),
            pytest.param("has.dot", id="dot_disallowed"),
            pytest.param("café", id="non_ascii_letter_disallowed"),
            pytest.param(123, id="non_str_int"),
            pytest.param(None, id="non_str_none"),
        ],
    )
    def test_rejects_invalid_identifiers(self, value: object) -> None:
        adapter = TypeAdapter(Identifier)
        with pytest.raises(ValidationError):
            adapter.validate_python(value)


# ---------------------------------------------------------------------------
# ColumnName & UtcDatetime constrained type alias tests
# ---------------------------------------------------------------------------
class TestConstrainedTypeAliases:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("a", id="single_character"),
            pytest.param("Customer ID", id="spaces_allowed"),
            pytest.param("order-total ($)", id="punctuation_allowed"),
            pytest.param("   ", id="whitespace_meets_min_length_1"),
        ],
    )
    def test_column_name_accepts_non_empty_strings(self, value: str) -> None:
        adapter = TypeAdapter(ColumnName)
        assert adapter.validate_python(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("", id="empty_string_rejected"),
            pytest.param(None, id="none_rejected"),
            pytest.param(42, id="int_rejected"),
        ],
    )
    def test_column_name_rejects_empty_or_non_string(self, value: object) -> None:
        adapter = TypeAdapter(ColumnName)
        with pytest.raises(ValidationError):
            adapter.validate_python(value)

    def test_utc_datetime_preserves_utc_aware_datetime(self) -> None:
        adapter = TypeAdapter(UtcDatetime)
        dt = datetime(2026, 12, 3, 15, 22, 0, tzinfo=UTC)
        validated = adapter.validate_python(dt)
        assert validated == dt
        assert validated.tzinfo is UTC

    def test_utc_datetime_normalizes_non_utc_offset_to_utc(self) -> None:
        adapter = TypeAdapter(UtcDatetime)
        est = timezone(timedelta(hours=-5))
        local_dt = datetime(2026, 12, 3, 10, 22, 0, tzinfo=est)
        validated = adapter.validate_python(local_dt)
        assert validated == datetime(2026, 12, 3, 15, 22, 0, tzinfo=UTC)
        assert validated.tzinfo is UTC

    def test_utc_datetime_parses_iso_offset_string_to_utc(self) -> None:
        adapter = TypeAdapter(UtcDatetime)
        validated = adapter.validate_python("2026-12-03T10:22:00-05:00")
        assert validated == datetime(2026, 12, 3, 15, 22, 0, tzinfo=UTC)
        assert validated.tzinfo is UTC

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(datetime(2026, 12, 3, 15, 22, 0), id="naive_datetime"),
            pytest.param("2026-12-03T15:22:00", id="naive_iso_string"),
            pytest.param("not-a-timestamp", id="invalid_string"),
            pytest.param(None, id="none"),
        ],
    )
    def test_utc_datetime_rejects_naive_or_invalid_values(self, value: object) -> None:
        adapter = TypeAdapter(UtcDatetime)
        with pytest.raises(ValidationError):
            adapter.validate_python(value)

    def test_alias_annotations_structure(self) -> None:
        expected_aliases = (
            (Identifier, str),
            (ColumnName, str),
            (UtcDatetime, AwareDatetime),
        )

        for alias, base_type in expected_aliases:
            assert get_origin(alias) is Annotated

            args = get_args(alias)
            assert args[0] is base_type
            assert len(args) >= 2


# ---------------------------------------------------------------------------
# Enum member, value & numeric exit-code conversion tests
# ---------------------------------------------------------------------------
class TestCoreEnumsAndExitConversion:
    def test_check_status_members_and_values(self) -> None:
        assert issubclass(CheckStatus, StrEnum)
        assert {m.name: m.value for m in CheckStatus} == {
            "PASSED": "PASSED",
            "FAILED": "FAILED",
            "ERROR": "ERROR",
            "SKIPPED": "SKIPPED",
        }
        assert CheckStatus("PASSED") is CheckStatus.PASSED
        assert CheckStatus("FAILED") is CheckStatus.FAILED
        assert CheckStatus("ERROR") is CheckStatus.ERROR

    def test_severity_members_and_values(self) -> None:
        assert issubclass(Severity, StrEnum)
        assert {m.name: m.value for m in Severity} == {
            "INFO": "INFO",
            "WARNING": "WARNING",
            "CRITICAL": "CRITICAL",
        }
        assert Severity("INFO") is Severity.INFO
        assert Severity("WARNING") is Severity.WARNING
        assert Severity("CRITICAL") is Severity.CRITICAL

    def test_exit_code_members_and_values(self) -> None:
        assert issubclass(ExitCode, StrEnum)
        assert {m.name: m.value for m in ExitCode} == {
            "OK": "OK",
            "CHECKS_FAILED": "CHECKS_FAILED",
            "RUN_ERROR": "RUN_ERROR",
        }

    @pytest.mark.parametrize(
        ("code", "expected_int"),
        [
            pytest.param(ExitCode.OK, 0, id="ok_to_0"),
            pytest.param(ExitCode.CHECKS_FAILED, 1, id="checks_failed_to_1"),
            pytest.param(ExitCode.RUN_ERROR, 2, id="run_error_to_2"),
        ],
    )
    def test_exit_code_numeric_conversion(
        self, code: ExitCode, expected_int: int
    ) -> None:
        via_method = code.to_int()
        via_helper = exit_code_to_int(code)
        assert via_method == expected_int
        assert via_helper == expected_int
        assert type(via_method) is int
        assert type(via_helper) is int

    @pytest.mark.parametrize("invalid_code", ["OK", 0, None, CheckStatus.PASSED])
    def test_exit_code_to_int_rejects_non_exit_code(self, invalid_code: object) -> None:
        with pytest.raises(ValueError, match="Unsupported ExitCode"):
            exit_code_to_int(invalid_code)  # type: ignore[arg-type]

    def test_reason_code_failed_data_quality_violations(self) -> None:
        expected_failed = {
            "NULL_THRESHOLD_EXCEEDED",
            "DUPLICATES_FOUND",
            "SCHEMA_CHANGED",
            "DRIFT_DETECTED",
            "ROW_COUNT_OUT_OF_BOUNDS",
            "COLUMN_MISSING",
            "UNAPPROVED_VALUE_FOUND",
            "SPELLING_CLUSTERS_DETECTED",
            "TYPOGRAPHICAL_NEAR_MATCH",
            "PATTERN_ANOMALIES_FOUND",
            "DATASET_NOT_FOUND",
            "CONFIGURATION_INVALID",
        }
        actual_names = {m.name for m in ReasonCode}
        assert expected_failed.issubset(actual_names)
        for name in expected_failed:
            assert ReasonCode[name].value == name

    def test_reason_code_error_operational_and_execution_failures(self) -> None:
        expected_error = {
            "DATASET_NOT_FOUND",
            "ENGINE_ERROR",
            "PLUGIN_LOAD_FAILED",
            "UNKNOWN_CHECK_TYPE",
            "CONFIGURATION_INVALID",
        }
        actual_names = {m.name for m in ReasonCode}
        assert expected_error.issubset(actual_names)
        for name in expected_error:
            assert ReasonCode[name].value == name

    def test_reason_code_passed_informational_milestones(self) -> None:
        assert ReasonCode.BASELINE_CREATED.value == "BASELINE_CREATED"
        assert ReasonCode("BASELINE_CREATED") is ReasonCode.BASELINE_CREATED


# ---------------------------------------------------------------------------
# Serialization compatibility tests
# ---------------------------------------------------------------------------
class TestSerializationCompatibility:
    @pytest.mark.parametrize(
        "enum_member",
        [
            CheckStatus.PASSED,
            CheckStatus.FAILED,
            CheckStatus.ERROR,
            Severity.INFO,
            Severity.WARNING,
            Severity.CRITICAL,
            ExitCode.OK,
            ExitCode.CHECKS_FAILED,
            ExitCode.RUN_ERROR,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ReasonCode.BASELINE_CREATED,
        ],
    )
    def test_strenum_json_and_string_compatibility(self, enum_member: StrEnum) -> None:
        assert isinstance(enum_member, str)
        assert f"{enum_member}" == enum_member.value
        assert json.loads(json.dumps(enum_member)) == enum_member.value


# ---------------------------------------------------------------------------
# Downstream consumer integration tests
# ---------------------------------------------------------------------------
class _AuditLedgerEntry(BaseModel):
    check_name: Identifier
    column: ColumnName
    evaluated_at: UtcDatetime
    status: CheckStatus
    severity: Severity
    exit_code: ExitCode
    reason: ReasonCode


def _derive_suite_exit_code(
    outcomes: list[tuple[CheckStatus, Severity]],
) -> ExitCode:
    """Reference suite exit-code aggregator representing downstream runner logic."""
    if any(status is CheckStatus.ERROR for status, _ in outcomes):
        return ExitCode.RUN_ERROR
    if any(
        status is CheckStatus.FAILED and severity is Severity.CRITICAL
        for status, severity in outcomes
    ):
        return ExitCode.CHECKS_FAILED
    return ExitCode.OK


class TestDownstreamConsumers:
    @pytest.mark.parametrize(
        ("code", "expected_status"),
        [
            (ExitCode.OK, 0),
            (ExitCode.CHECKS_FAILED, 1),
            (ExitCode.RUN_ERROR, 2),
        ],
    )
    def test_cli_sys_exit_uses_numeric_exit_code(
        self, code: ExitCode, expected_status: int
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            sys.exit(code.to_int())
        assert exc_info.value.code == expected_status

    @pytest.mark.parametrize(
        ("outcomes", "expected_exit_code", "expected_numeric"),
        [
            pytest.param(
                [(CheckStatus.PASSED, Severity.CRITICAL)],
                ExitCode.OK,
                0,
                id="all_passed_returns_ok_0",
            ),
            pytest.param(
                [
                    (CheckStatus.PASSED, Severity.CRITICAL),
                    (CheckStatus.FAILED, Severity.WARNING),
                    (CheckStatus.FAILED, Severity.INFO),
                ],
                ExitCode.OK,
                0,
                id="warning_and_info_failures_non_blocking_0",
            ),
            pytest.param(
                [
                    (CheckStatus.FAILED, Severity.WARNING),
                    (CheckStatus.FAILED, Severity.CRITICAL),
                ],
                ExitCode.CHECKS_FAILED,
                1,
                id="critical_failure_blocks_with_1",
            ),
            pytest.param(
                [
                    (CheckStatus.FAILED, Severity.CRITICAL),
                    (CheckStatus.ERROR, Severity.INFO),
                ],
                ExitCode.RUN_ERROR,
                2,
                id="run_error_outranks_critical_failure_with_2",
            ),
        ],
    )
    def test_suite_exit_code_precedence_and_cli_mapping(
        self,
        outcomes: list[tuple[CheckStatus, Severity]],
        expected_exit_code: ExitCode,
        expected_numeric: int,
    ) -> None:
        derived = _derive_suite_exit_code(outcomes)
        assert derived is expected_exit_code
        assert derived.to_int() == expected_numeric

    def test_downstream_audit_model_enforces_constraints_and_roundtrips(self) -> None:
        est = timezone(timedelta(hours=-5))
        entry = _AuditLedgerEntry(
            check_name="null_rate_check",
            column="Customer ID",
            evaluated_at=datetime(2026, 12, 3, 10, 22, 0, tzinfo=est),
            status=CheckStatus.FAILED,
            severity=Severity.CRITICAL,
            exit_code=ExitCode.CHECKS_FAILED,
            reason=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

        assert entry.evaluated_at == datetime(2026, 12, 3, 15, 22, 0, tzinfo=UTC)
        assert entry.exit_code.to_int() == 1

        raw_json = entry.model_dump_json()
        parsed = json.loads(raw_json)
        assert parsed["exit_code"] == "CHECKS_FAILED"
        assert parsed["evaluated_at"] == "2026-12-03T15:22:00Z"

        restored = _AuditLedgerEntry.model_validate_json(raw_json)
        assert restored == entry

    def test_downstream_audit_model_rejects_empty_column_and_naive_timestamp(
        self,
    ) -> None:
        with pytest.raises(ValidationError):
            _AuditLedgerEntry(
                check_name="null_rate_check",
                column="",
                evaluated_at=datetime(2026, 12, 3, 15, 22, 0, tzinfo=UTC),
                status=CheckStatus.PASSED,
                severity=Severity.INFO,
                exit_code=ExitCode.OK,
                reason=ReasonCode.BASELINE_CREATED,
            )

        with pytest.raises(ValidationError):
            _AuditLedgerEntry(
                check_name="null_rate_check",
                column="Customer ID",
                evaluated_at=datetime(2026, 12, 3, 15, 22, 0),
                status=CheckStatus.PASSED,
                severity=Severity.INFO,
                exit_code=ExitCode.OK,
                reason=ReasonCode.BASELINE_CREATED,
            )
