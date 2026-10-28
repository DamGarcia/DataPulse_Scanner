"""Define check and run result models, outcome validation, and exit-code derivation."""

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Annotated, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from src.datapulse.core.models.common import (
    CheckStatus,
    ExitCode,
    Identifier,
    ReasonCode,
    Severity,
    UtcDatetime,
)

# =====================================================================
# EXTENDED VALIDATION CONFIGURATION
# =====================================================================
# Extends your data-problem vs config-problem split validation mapping
# to support the new textual and pattern analysis engines.
ALLOWED_REASONS: Mapping[CheckStatus, frozenset[ReasonCode | None]] = {
    CheckStatus.PASSED: frozenset({None, ReasonCode.BASELINE_CREATED}),
    CheckStatus.FAILED: frozenset(
        {
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            ReasonCode.DUPLICATES_FOUND,
            ReasonCode.COLUMN_MISSING,
            ReasonCode.SCHEMA_CHANGED,
            ReasonCode.DRIFT_EXCEEDED,
            # Text & Pattern Engine additions:
            ReasonCode.UNAPPROVED_VALUE_FOUND,         # Check 1: Cross-Table Parity failure
            ReasonCode.SPELLING_CLUSTERS_DETECTED,      # Check 2: Within-table spelling inconsistency
            ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,       # Check 3: Levenshtein distance flags
            ReasonCode.PATTERN_ANOMALIES_FOUND,         # Check 4: Date, whitespace, or UOM exceptions
        }
    ),
    CheckStatus.ERROR: frozenset(
        {
            ReasonCode.DATASET_NOT_FOUND,
            ReasonCode.ENGINE_ERROR,
            ReasonCode.PLUGIN_LOAD_FAILED,
            ReasonCode.UNKNOWN_CHECK_TYPE,
        }
    ),
}

_STATUS_FOR_EXIT: Mapping[ExitCode, CheckStatus] = {
    ExitCode.OK: CheckStatus.PASSED,
    ExitCode.CHECKS_FAILED: CheckStatus.FAILED,
    ExitCode.RUN_ERROR: CheckStatus.ERROR,
}


class CheckResult(BaseModel):
    """The result of a single check, including metrics and a human-readable message."""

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
        if self.reason_code not in ALLOWED_REASONS[self.status]:
            raise ValueError(
                f"reason_code {self.reason_code!r} is not valid for status {self.status.value}"
            )
        return self

    @property
    def is_blocking(self) -> bool:
        """Whether this check failure should block a CI/CD pipeline."""
        return self.status is CheckStatus.FAILED and self.severity is Severity.CRITICAL


def derive_exit_code(results: Iterable[CheckResult]) -> ExitCode:
    """The exit-code decision table. ERROR outranks FAILED: an incomplete run cannot be trusted."""
    materialized = tuple(results)
    if any(r.status is CheckStatus.ERROR for r in materialized):
        return ExitCode.RUN_ERROR
    if any(r.is_blocking for r in materialized):
        return ExitCode.CHECKS_FAILED
    return ExitCode.OK


class Run(BaseModel):
    """The outcome of a single run, including all check results and the overall status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: UUID = Field(default_factory=uuid4)
    suite_name: Identifier
    dataset_name: Identifier
    # Hash of the spec as executed, so a rule change between two runs is visible in the audit trail.
    spec_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    started_at: UtcDatetime
    finished_at: UtcDatetime
    overall_status: CheckStatus
    exit_code: ExitCode
    results: Annotated[tuple[CheckResult, ...], Field(min_length=1)]

    @classmethod
    def from_results(
        cls,
        *,
        suite_name: str,
        dataset_name: str,
        spec_sha256: str,
        started_at: datetime,
        finished_at: datetime,
        results: Iterable[CheckResult],
    ) -> Self:
        """Construct a Run from its components, deriving overall_status and exit_code from the results."""
        # Single construction path: status and exit code are derived, never hand-set.
        collected = tuple(results)
        exit_code = derive_exit_code(collected)
        return cls(
            suite_name=suite_name,
            dataset_name=dataset_name,
            spec_sha256=spec_sha256,
            started_at=started_at,
            finished_at=finished_at,
            overall_status=_STATUS_FOR_EXIT[exit_code],
            exit_code=exit_code,
            results=collected,
        )

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at precedes started_at")
        names = [r.check_name for r in self.results]
        if len(names) != len(set(names)):
            raise ValueError("duplicate check_name in results")
        # Only the stable status<->exit pairing is checked here, not the derivation from results,
        # so historical rows still load if the decision table changes in a later version.
        if _STATUS_FOR_EXIT[self.exit_code] is not self.overall_status:
            raise ValueError("overall_status does not match exit_code")
        return self
