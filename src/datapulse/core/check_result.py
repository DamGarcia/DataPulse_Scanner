"""Check result, run aggregation models, and deterministic exit-code derivation logic.

Enforces Pydantic V2 immutable data contracts, validating that reason codes correspond
strictly to check statuses and computing overall pipeline exit codes via precedence rules.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from datapulse.core.common import (
    CheckStatus,
    ExitCode,
    Identifier,
    ReasonCode,
    Severity,
    UtcDatetime,
)

# Immutable mapping enforcing valid (Status -> ReasonCode) relationships
ALLOWED_REASONS: Mapping[CheckStatus, frozenset[ReasonCode | None]] = {
    CheckStatus.PASSED: frozenset({None, ReasonCode.BASELINE_CREATED}),
    CheckStatus.FAILED: frozenset(
        {
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ReasonCode.DUPLICATES_FOUND,
            ReasonCode.COLUMN_MISSING,
            ReasonCode.ROW_COUNT_OUT_OF_BOUNDS,
            ReasonCode.SCHEMA_CHANGED,
            ReasonCode.DRIFT_DETECTED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
        }
    ),
    CheckStatus.ERROR: frozenset(
        {
            ReasonCode.DATASET_NOT_FOUND,
            ReasonCode.ENGINE_ERROR,
            ReasonCode.PLUGIN_LOAD_FAILED,
            ReasonCode.UNKNOWN_CHECK_TYPE,
            ReasonCode.CONFIGURATION_INVALID,
        }
    ),
    CheckStatus.SKIPPED: frozenset({ReasonCode.EMPTY_TARGET}),
}

_STATUS_FOR_EXIT: Mapping[ExitCode, CheckStatus] = {
    ExitCode.OK: CheckStatus.PASSED,
    ExitCode.CHECKS_FAILED: CheckStatus.FAILED,
    ExitCode.RUN_ERROR: CheckStatus.ERROR,
}


class CheckResult(BaseModel):
    """Immutable result outcome for a single evaluator execution.

    Attributes:
        check_name: Distinct name assigned to this check execution.
        check_type: Family identifier of the check evaluator (e.g., 'not_null').
        severity: Configured severity level (INFO, WARNING, CRITICAL).
        status: Final evaluation outcome (PASSED, FAILED, ERROR).
        reason_code: Machine-readable reason identifier from ALLOWED_REASONS.
        message: Human-readable diagnostic description of the findings.
        metrics: Structured metrics ordered by check summary first, error/failure
            diagnostics second, and per-stage timings (`stage_timings_ms`) third.
        duration_ms: Total wall-clock execution time captured in integer milliseconds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_name: Identifier
    check_type: Identifier
    severity: Severity
    status: CheckStatus
    reason_code: ReasonCode | None = None
    message: str
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    duration_ms: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _reason_matches_status(self) -> Self:
        """Enforces that assigned reason_code is valid for the given status."""
        if self.reason_code not in ALLOWED_REASONS[self.status]:
            raise ValueError(
                f"reason_code {self.reason_code!r} is not valid for status {self.status.value}"
            )
        return self

    @property
    def is_blocking(self) -> bool:
        """Evaluates whether this failure should halt a CI/CD pre-approval gate."""
        return self.status is CheckStatus.FAILED and self.severity is Severity.CRITICAL


def derive_exit_code(results: Iterable[CheckResult]) -> ExitCode:
    """Computes final operating system exit code via strict priority precedence.

    Precedence Order:
    1. ERROR outranks all: any unhandled exception yields RUN_ERROR.
    2. Any CRITICAL check FAILED yields CHECKS_FAILED.
    3. Otherwise, yields OK (including WARNING or INFO failures).

    Args:
        results: Collection of evaluated CheckResult instances.

    Returns:
        ExitCode: The resulting exit code enumeration value.
    """
    materialized = tuple(results)
    if any(r.status is CheckStatus.ERROR for r in materialized):
        return ExitCode.RUN_ERROR
    if any(r.is_blocking for r in materialized):
        return ExitCode.CHECKS_FAILED
    return ExitCode.OK


class ScanScope(BaseModel):
    """Human-readable scope used for a scanner UI run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mkv_number: str
    request_ids: tuple[int, ...]
    request_id_column: str
    source_system_filter: str | None = None


class Run(BaseModel):
    """Master record representing the holistic execution of a test suite run.

    Attributes:
        run_id: Unique UUID assigned to this evaluation run.
        suite_name: Identifier of the executing validation suite.
        dataset_name: Target dataset name.
        spec_sha256: SHA-256 fingerprint of the suite spec used for audit change tracking.
        started_at: UTC timestamp marking execution commencement.
        finished_at: UTC timestamp marking execution completion.
        overall_status: Holistic status derived from exit_code.
        exit_code: Deterministic exit code computed via derive_exit_code.
        results: Tuple containing each individual CheckResult.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: UUID = Field(default_factory=uuid4)
    suite_name: Identifier
    dataset_name: Identifier
    environment: Literal["DEV", "TEST", "UAT", "PROD"]
    catalog: Identifier
    source_relation: str | None = None
    source_version: Annotated[StrictInt, Field(ge=0)] | None = None
    comparison_relation: str | None = None
    comparison_version: Annotated[StrictInt, Field(ge=0)] | None = None
    run_actor: str | None = None
    profile_name: str | None = None
    profile_sha256: (
        Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None
    ) = None
    scan_scope: ScanScope | None = None
    spec_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    started_at: UtcDatetime
    finished_at: UtcDatetime
    overall_status: CheckStatus
    exit_code: ExitCode
    results: Annotated[tuple[CheckResult, ...], Field(min_length=1)]

    @property
    def posix_exit_code(self) -> int:
        """Return the numeric POSIX exit code (0, 1, or 2) for CLI/process termination."""
        return self.exit_code.to_int()

    @classmethod
    def from_results(
        cls,
        *,
        suite_name: str,
        dataset_name: str,
        environment: Literal["DEV", "TEST", "UAT", "PROD"] | None = None,
        catalog: str | None = None,
        source_relation: str | None = None,
        source_version: int | None = None,
        comparison_relation: str | None = None,
        comparison_version: int | None = None,
        run_actor: str | None = None,
        profile_name: str | None = None,
        profile_sha256: str | None = None,
        scan_scope: ScanScope | None = None,
        spec_sha256: str,
        started_at: datetime,
        finished_at: datetime,
        results: Iterable[CheckResult],
    ) -> Self:
        """Constructs a validated Run model deriving overall status and exit code."""
        if environment is None:
            raise ValidationError.from_exception_data(
                cls.__name__,
                [{"type": "missing", "loc": ("environment",), "input": None}],
            )
        if catalog is None:
            raise ValidationError.from_exception_data(
                cls.__name__,
                [{"type": "missing", "loc": ("catalog",), "input": None}],
            )
        collected = tuple(results)
        exit_code = derive_exit_code(collected)
        return cls(
            suite_name=suite_name,
            dataset_name=dataset_name,
            environment=environment,
            catalog=catalog,
            source_relation=source_relation,
            source_version=source_version,
            comparison_relation=comparison_relation,
            comparison_version=comparison_version,
            run_actor=run_actor,
            profile_name=profile_name,
            profile_sha256=profile_sha256,
            scan_scope=scan_scope,
            spec_sha256=spec_sha256,
            started_at=started_at,
            finished_at=finished_at,
            overall_status=_STATUS_FOR_EXIT[exit_code],
            exit_code=exit_code,
            results=collected,
        )

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        """Validates execution chronology, unique check names, and derived exit status."""
        if self.source_version is not None and not self.source_relation:
            raise ValueError("source_version requires source_relation")
        if self.comparison_version is not None and not self.comparison_relation:
            raise ValueError("comparison_version requires comparison_relation")
        if self.comparison_relation and self.comparison_version is None:
            raise ValueError("comparison_relation requires comparison_version")
        if self.source_relation and self.source_version is None:
            raise ValueError("source_relation requires source_version")
        if self.source_relation and not self.profile_sha256:
            raise ValueError("Databricks source_relation requires profile_sha256")
        if self.source_relation and not self.profile_name:
            raise ValueError("Databricks source_relation requires profile_name")
        if self.source_relation and not self.run_actor:
            raise ValueError("Databricks source_relation requires run_actor")
        if self.run_actor is not None and not self.run_actor.strip():
            raise ValueError("run_actor must be non-empty when provided")
        if self.finished_at < self.started_at:
            raise ValueError("finished_at precedes started_at")
        names = [r.check_name for r in self.results]
        if len(names) != len(set(names)):
            raise ValueError("duplicate check_name in results")
        expected_exit = derive_exit_code(self.results)
        if self.exit_code is not expected_exit:
            raise ValueError(
                f"exit_code {self.exit_code.value!r} does not match derived "
                f"{expected_exit.value!r} from results"
            )
        if _STATUS_FOR_EXIT[self.exit_code] is not self.overall_status:
            raise ValueError("overall_status does not match exit_code")
        return self
