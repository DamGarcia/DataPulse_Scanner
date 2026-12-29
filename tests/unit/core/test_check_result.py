"""Unit tests for CheckResult, Run, and exit-code derivation.

Verifies:
    - Pydantic model construction and validation.
    - Status-to-reason-code compatibility.
    - Immutable model contracts and forbidden extra fields.
    - Blocking failure determination.
    - Deterministic exit-code precedence.
    - Run aggregation and derived overall status.
    - Execution chronology and check-name uniqueness.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from datapulse.core.check_result import (
    ALLOWED_REASONS,
    CheckResult,
    Run,
    derive_exit_code,
)
from datapulse.core.common import (
    CheckStatus,
    ExitCode,
    ReasonCode,
    Severity,
)
from tests.unit.unit_test_utils import assert_check_outcome

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

# ---------------------------------------------------------------------------
# Shared test factories
# ---------------------------------------------------------------------------

SPEC_SHA256 = "a" * 64

STARTED_AT = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)

FINISHED_AT = datetime(2026, 12, 2, 10, 5, tzinfo=UTC)


def make_result(
    *,
    check_name: str = "test_check",
    check_type: str = "not_null",
    severity: Severity = Severity.INFO,
    status: CheckStatus = CheckStatus.PASSED,
    reason_code: ReasonCode | None = None,
    message: str = "Check completed successfully",
    metrics: dict | None = None,
    duration_ms: int = 100,
) -> CheckResult:
    """Construct a valid CheckResult with overridable attributes."""
    return CheckResult(
        check_name=check_name,
        check_type=check_type,
        severity=severity,
        status=status,
        reason_code=reason_code,
        message=message,
        metrics=metrics if metrics is not None else {},
        duration_ms=duration_ms,
    )


def make_run(
    *,
    suite_name: str = "test_suite",
    dataset_name: str = "test_dataset",
    environment: str = "DEV",
    catalog: str = "LOCAL",
    spec_sha256: str = SPEC_SHA256,
    started_at: datetime = STARTED_AT,
    finished_at: datetime = FINISHED_AT,
    overall_status: CheckStatus = CheckStatus.PASSED,
    exit_code: ExitCode = ExitCode.OK,
    results: tuple[CheckResult, ...] | None = None,
) -> Run:
    """Construct a valid Run with overridable attributes."""
    return Run(
        suite_name=suite_name,
        dataset_name=dataset_name,
        environment=environment,
        catalog=catalog,
        spec_sha256=spec_sha256,
        started_at=started_at,
        finished_at=finished_at,
        overall_status=overall_status,
        exit_code=exit_code,
        results=(results if results is not None else (make_result(),)),
    )


# ===========================================================================
# CheckResult
# ===========================================================================


class TestCheckResult:
    """Tests for the immutable CheckResult model."""

    def test_constructs_valid_result(self) -> None:
        result = make_result()

        assert result.check_name == "test_check"
        assert result.check_type == "not_null"
        assert result.status is CheckStatus.PASSED
        assert result.reason_code is None
        assert result.message == "Check completed successfully"
        assert result.duration_ms == 100
        assert result.metrics == {}

    def test_accepts_valid_explicit_reason_code(self) -> None:
        result = make_result(
            status=CheckStatus.PASSED,
            reason_code=ReasonCode.BASELINE_CREATED,
        )

        assert result.reason_code is ReasonCode.BASELINE_CREATED

    def test_accepts_valid_metrics(self) -> None:
        metrics = {
            "total_rows": 1000,
            "failed_rows": 12,
            "failure_rate": 0.012,
            "stage_timings_ms": {
                "pre_check": 10,
                "execute": 80,
            },
        }

        result = make_result(metrics=metrics)

        assert result.metrics == metrics

    def test_metrics_default_factory_creates_independent_dictionaries(
        self,
    ) -> None:
        first = make_result(check_name="first")
        second = make_result(check_name="second")

        assert first.metrics == {}
        assert second.metrics == {}
        assert first.metrics is not second.metrics

    def test_uses_shared_outcome_assertion_helper(self) -> None:
        result = make_result(
            status=CheckStatus.PASSED,
            reason_code=None,
            duration_ms=100,
        )

        assert_check_outcome(
            result,
            status=CheckStatus.PASSED,
            reason_code=None,
        )

    @pytest.mark.parametrize(
        "duration_ms",
        [-1, -100],
    )
    def test_rejects_negative_duration(
        self,
        duration_ms: int,
    ) -> None:
        with pytest.raises(ValidationError):
            make_result(duration_ms=duration_ms)

    def test_accepts_zero_duration(self) -> None:
        result = make_result(duration_ms=0)

        assert result.duration_ms == 0

    def test_rejects_non_integer_duration(self) -> None:
        with pytest.raises(ValidationError):
            CheckResult(
                check_name="test_check",
                check_type="not_null",
                severity=Severity.INFO,
                status=CheckStatus.PASSED,
                message="Completed",
                duration_ms=1.5,
            )

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            CheckResult(
                check_name="test_check",
                check_type="not_null",
                severity=Severity.INFO,
                status=CheckStatus.PASSED,
                message="Completed",
                duration_ms=100,
                unexpected_field="invalid",
            )

    def test_model_is_immutable(self) -> None:
        result = make_result()

        with pytest.raises(ValidationError):
            result.message = "Modified message"

    def test_metrics_reject_unsupported_values(self) -> None:
        with pytest.raises(ValidationError):
            make_result(
                metrics={"invalid": object()},
            )


# ===========================================================================
# Status and reason-code compatibility
# ===========================================================================


class TestCheckResultReasonValidation:
    """Tests strict status-to-reason-code compatibility."""

    @pytest.mark.parametrize(
        ("status", "reason_code"),
        [
            (CheckStatus.PASSED, None),
            (CheckStatus.PASSED, ReasonCode.BASELINE_CREATED),
            (
                CheckStatus.FAILED,
                ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.DUPLICATES_FOUND,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.COLUMN_MISSING,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.ROW_COUNT_OUT_OF_BOUNDS,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.SCHEMA_CHANGED,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.DRIFT_DETECTED,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.UNAPPROVED_VALUE_FOUND,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.SPELLING_CLUSTERS_DETECTED,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.PATTERN_ANOMALIES_FOUND,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.DATASET_NOT_FOUND,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.ENGINE_ERROR,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.PLUGIN_LOAD_FAILED,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.UNKNOWN_CHECK_TYPE,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.CONFIGURATION_INVALID,
            ),
        ],
    )
    def test_accepts_allowed_status_reason_combinations(
        self,
        status: CheckStatus,
        reason_code: ReasonCode | None,
    ) -> None:
        result = make_result(
            status=status,
            reason_code=reason_code,
        )

        assert result.status is status
        assert result.reason_code is reason_code

    @pytest.mark.parametrize(
        ("status", "reason_code"),
        [
            (
                CheckStatus.PASSED,
                ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ),
            (
                CheckStatus.PASSED,
                ReasonCode.DATASET_NOT_FOUND,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.BASELINE_CREATED,
            ),
            (
                CheckStatus.FAILED,
                ReasonCode.DATASET_NOT_FOUND,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.BASELINE_CREATED,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ),
            (
                CheckStatus.ERROR,
                ReasonCode.DRIFT_DETECTED,
            ),
        ],
    )
    def test_rejects_invalid_status_reason_combinations(
        self,
        status: CheckStatus,
        reason_code: ReasonCode,
    ) -> None:
        with pytest.raises(ValidationError):
            make_result(
                status=status,
                reason_code=reason_code,
            )

    def test_failed_status_requires_allowed_failure_reason(self) -> None:
        with pytest.raises(ValidationError):
            make_result(
                status=CheckStatus.FAILED,
                reason_code=None,
            )

    def test_error_status_requires_allowed_error_reason(self) -> None:
        with pytest.raises(ValidationError):
            make_result(
                status=CheckStatus.ERROR,
                reason_code=None,
            )

    def test_allowed_reasons_cover_all_check_statuses(self) -> None:
        assert set(ALLOWED_REASONS) == set(CheckStatus)

    def test_allowed_reasons_are_frozen_sets(self) -> None:
        assert all(
            isinstance(reasons, frozenset) for reasons in ALLOWED_REASONS.values()
        )


# ===========================================================================
# CheckResult blocking behavior
# ===========================================================================


class TestCheckResultBlocking:
    """Tests severity-dependent blocking behavior."""

    def test_critical_failure_is_blocking(self) -> None:
        result = make_result(
            severity=Severity.CRITICAL,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

        assert result.is_blocking is True

    @pytest.mark.parametrize(
        "severity",
        [
            Severity.INFO,
            Severity.WARNING,
        ],
    )
    def test_non_critical_failure_is_not_blocking(
        self,
        severity: Severity,
    ) -> None:
        result = make_result(
            severity=severity,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

        assert result.is_blocking is False

    @pytest.mark.parametrize(
        "severity",
        [
            Severity.INFO,
            Severity.WARNING,
            Severity.CRITICAL,
        ],
    )
    def test_passed_result_is_never_blocking(
        self,
        severity: Severity,
    ) -> None:
        result = make_result(severity=severity)

        assert result.is_blocking is False

    def test_error_result_is_not_classified_as_blocking(self) -> None:
        result = make_result(
            severity=Severity.CRITICAL,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )

        assert result.is_blocking is False


# ===========================================================================
# Exit-code derivation
# ===========================================================================


class TestDeriveExitCode:
    """Tests deterministic pipeline exit-code precedence."""

    def test_returns_ok_for_empty_results(self) -> None:
        assert derive_exit_code([]) is ExitCode.OK

    def test_returns_ok_when_all_checks_pass(self) -> None:
        results = [
            make_result(check_name="check_a"),
            make_result(check_name="check_b"),
        ]

        assert derive_exit_code(results) is ExitCode.OK

    def test_returns_ok_for_info_failure(self) -> None:
        result = make_result(
            severity=Severity.INFO,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

        assert derive_exit_code([result]) is ExitCode.OK

    def test_returns_ok_for_warning_failure(self) -> None:
        result = make_result(
            severity=Severity.WARNING,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DUPLICATES_FOUND,
        )

        assert derive_exit_code([result]) is ExitCode.OK

    def test_returns_checks_failed_for_critical_failure(self) -> None:
        result = make_result(
            severity=Severity.CRITICAL,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
        )

        assert derive_exit_code([result]) is ExitCode.CHECKS_FAILED

    def test_returns_run_error_for_error_status(self) -> None:
        result = make_result(
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )

        assert derive_exit_code([result]) is ExitCode.RUN_ERROR

    def test_error_outranks_critical_failure(self) -> None:
        results = [
            make_result(
                check_name="critical_check",
                severity=Severity.CRITICAL,
                status=CheckStatus.FAILED,
                reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ),
            make_result(
                check_name="error_check",
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
            ),
        ]

        assert derive_exit_code(results) is ExitCode.RUN_ERROR

    def test_critical_failure_outranks_non_blocking_failures(self) -> None:
        results = [
            make_result(
                check_name="info_check",
                severity=Severity.INFO,
                status=CheckStatus.FAILED,
                reason_code=ReasonCode.DUPLICATES_FOUND,
            ),
            make_result(
                check_name="warning_check",
                severity=Severity.WARNING,
                status=CheckStatus.FAILED,
                reason_code=ReasonCode.SCHEMA_CHANGED,
            ),
            make_result(
                check_name="critical_check",
                severity=Severity.CRITICAL,
                status=CheckStatus.FAILED,
                reason_code=ReasonCode.DRIFT_DETECTED,
            ),
        ]

        assert derive_exit_code(results) is ExitCode.CHECKS_FAILED

    def test_accepts_generator_input(self) -> None:
        results = (make_result(check_name=f"check_{index}") for index in range(3))

        assert derive_exit_code(results) is ExitCode.OK

    def test_does_not_consume_generator_more_than_once(self) -> None:
        results = (make_result(check_name=f"check_{index}") for index in range(3))

        exit_code = derive_exit_code(results)

        assert exit_code is ExitCode.OK


# ===========================================================================
# Run construction
# ===========================================================================


class TestRun:
    """Tests the immutable Run aggregation model."""

    def test_constructs_valid_run(self) -> None:
        result = make_result()

        run = make_run(results=(result,))

        assert isinstance(run.run_id, UUID)
        assert run.suite_name == "test_suite"
        assert run.dataset_name == "test_dataset"
        assert run.spec_sha256 == SPEC_SHA256
        assert run.started_at == STARTED_AT
        assert run.finished_at == FINISHED_AT
        assert run.overall_status is CheckStatus.PASSED
        assert run.exit_code is ExitCode.OK
        assert run.results == (result,)

    def test_generates_unique_run_ids(self) -> None:
        first = make_run()
        second = make_run()

        assert first.run_id != second.run_id

    def test_accepts_explicit_run_id(self) -> None:
        run_id = UUID("12345678-1234-5678-1234-567812345678")

        run = Run(
            run_id=run_id,
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            overall_status=CheckStatus.PASSED,
            exit_code=ExitCode.OK,
            results=(make_result(),),
        )

        assert run.run_id == run_id

    def test_accepts_multiple_results(self) -> None:
        results = (
            make_result(check_name="check_a"),
            make_result(check_name="check_b"),
            make_result(check_name="check_c"),
        )

        run = make_run(results=results)

        assert len(run.results) == 3
        assert run.results == results

    def test_rejects_empty_results(self) -> None:
        with pytest.raises(ValidationError):
            make_run(results=())

    def test_rejects_invalid_spec_hash_length(self) -> None:
        with pytest.raises(ValidationError):
            make_run(spec_sha256="a" * 63)

    def test_rejects_invalid_spec_hash_characters(self) -> None:
        with pytest.raises(ValidationError):
            make_run(spec_sha256="g" * 64)

    def test_rejects_uppercase_spec_hash(self) -> None:
        with pytest.raises(ValidationError):
            make_run(spec_sha256="A" * 64)

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            Run(
                suite_name="test_suite",
                dataset_name="test_dataset",
                environment="DEV",
                catalog="LOCAL",
                spec_sha256=SPEC_SHA256,
                started_at=STARTED_AT,
                finished_at=FINISHED_AT,
                overall_status=CheckStatus.PASSED,
                exit_code=ExitCode.OK,
                results=(make_result(),),
                unexpected_field="invalid",
            )

    def test_run_model_is_immutable(self) -> None:
        run = make_run()

        with pytest.raises(ValidationError):
            run.suite_name = "modified_suite"


# ===========================================================================
# Run.from_results
# ===========================================================================


class TestRunFromResults:
    """Tests derived Run construction."""

    def test_derives_successful_run(self) -> None:
        results = [
            make_result(check_name="check_a"),
            make_result(check_name="check_b"),
        ]

        run = Run.from_results(
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            results=results,
        )

        assert run.exit_code is ExitCode.OK
        assert run.overall_status is CheckStatus.PASSED
        assert run.results == tuple(results)

    def test_requires_environment_and_catalog(self) -> None:
        with pytest.raises(ValidationError):
            Run.from_results(
                suite_name="test_suite",
                dataset_name="test_dataset",
                spec_sha256=SPEC_SHA256,
                started_at=STARTED_AT,
                finished_at=FINISHED_AT,
                results=[make_result()],
            )

    def test_derives_failed_run_from_critical_failure(self) -> None:
        results = [
            make_result(
                check_name="critical_check",
                severity=Severity.CRITICAL,
                status=CheckStatus.FAILED,
                reason_code=ReasonCode.NULL_THRESHOLD_EXCEEDED,
            )
        ]

        run = Run.from_results(
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            results=results,
        )

        assert run.exit_code is ExitCode.CHECKS_FAILED
        assert run.overall_status is CheckStatus.FAILED

    def test_derives_error_run(self) -> None:
        results = [
            make_result(
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
            )
        ]

        run = Run.from_results(
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            results=results,
        )

        assert run.exit_code is ExitCode.RUN_ERROR
        assert run.overall_status is CheckStatus.ERROR

    def test_accepts_generator_results(self) -> None:
        results = (make_result(check_name=f"check_{index}") for index in range(3))

        run = Run.from_results(
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            results=results,
        )

        assert len(run.results) == 3

    def test_rejects_empty_results(self) -> None:
        with pytest.raises(ValidationError):
            Run.from_results(
                suite_name="test_suite",
                dataset_name="test_dataset",
                environment="DEV",
                catalog="LOCAL",
                spec_sha256=SPEC_SHA256,
                started_at=STARTED_AT,
                finished_at=FINISHED_AT,
                results=[],
            )

    def test_generates_run_id_when_using_factory(self) -> None:
        run = Run.from_results(
            suite_name="test_suite",
            dataset_name="test_dataset",
            environment="DEV",
            catalog="LOCAL",
            spec_sha256=SPEC_SHA256,
            started_at=STARTED_AT,
            finished_at=FINISHED_AT,
            results=[make_result()],
        )

        assert isinstance(run.run_id, UUID)


# ===========================================================================
# Run invariants
# ===========================================================================


class TestRunInvariants:
    """Tests Run-level execution and aggregation invariants."""

    def test_rejects_finished_at_before_started_at(self) -> None:
        with pytest.raises(
            ValidationError,
            match="finished_at precedes started_at",
        ):
            make_run(
                started_at=FINISHED_AT,
                finished_at=STARTED_AT,
            )

    def test_accepts_identical_start_and_finish_timestamps(self) -> None:
        run = make_run(
            started_at=STARTED_AT,
            finished_at=STARTED_AT,
        )

        assert run.started_at == run.finished_at

    def test_rejects_duplicate_check_names(self) -> None:
        results = (
            make_result(check_name="duplicate_check"),
            make_result(check_name="duplicate_check"),
        )

        with pytest.raises(
            ValidationError,
            match="duplicate check_name in results",
        ):
            make_run(results=results)

    def test_accepts_distinct_check_names(self) -> None:
        results = (
            make_result(check_name="check_a"),
            make_result(check_name="check_b"),
        )

        run = make_run(results=results)

        assert len(run.results) == 2

    @pytest.mark.parametrize(
        ("exit_code", "overall_status"),
        [
            (ExitCode.OK, CheckStatus.FAILED),
            (ExitCode.CHECKS_FAILED, CheckStatus.PASSED),
            (ExitCode.RUN_ERROR, CheckStatus.FAILED),
            (ExitCode.OK, CheckStatus.ERROR),
            (ExitCode.CHECKS_FAILED, CheckStatus.ERROR),
        ],
    )
    def test_rejects_inconsistent_exit_code_and_status(
        self,
        exit_code: ExitCode,
        overall_status: CheckStatus,
    ) -> None:
        with pytest.raises(
            ValidationError,
        ):
            make_run(
                exit_code=exit_code,
                overall_status=overall_status,
            )

    def test_rejects_extra_result_names_even_when_other_fields_are_valid(
        self,
    ) -> None:
        results = (
            make_result(check_name="check_a"),
            make_result(check_name="check_a"),
        )

        with pytest.raises(ValidationError):
            Run.from_results(
                suite_name="test_suite",
                dataset_name="test_dataset",
                environment="DEV",
                catalog="LOCAL",
                spec_sha256=SPEC_SHA256,
                started_at=STARTED_AT,
                finished_at=FINISHED_AT,
                results=results,
            )
