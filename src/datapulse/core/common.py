"""Domain enums, type constraints, and outcome classifications for the DataPulse engine.

Defines the core vocabulary for check execution states, severity gating, exit code
derivation, and granular reason codes classifying data quality defects versus engine faults.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, StringConstraints

# Standard domain type aliases used across specifications and audit ledgers
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
ColumnName = Annotated[str, StringConstraints(min_length=1)]
QualifiedTableName = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*){0,2}$"
    ),
]


def _to_utc(value: datetime) -> datetime:
    """Normalize a timezone-aware datetime to UTC."""
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


class CheckStatus(StrEnum):
    """Lifecycle execution status representing the final outcome of an individual check."""

    PASSED = "PASSED"  # Evaluated constraint satisfied
    FAILED = "FAILED"  # Data quality boundary breached
    ERROR = "ERROR"  # Infrastructure, missing column, or configuration crash
    SKIPPED = "SKIPPED"  # Not assessed


class Severity(StrEnum):
    """Severity tier determining CI/CD build blocking behavior on check failure."""

    INFO = "INFO"  # Recorded for observability; never blocks pipelines.
    WARNING = "WARNING"  # Generates alert notifications; non-blocking.
    CRITICAL = "CRITICAL"  # Data quality breach that blocks CI/CD when failed.


class ExitCode(StrEnum):
    """Operating system exit classifications returned by the runner process upon completion."""

    OK = "OK"  # All checks passed or warnings only
    CHECKS_FAILED = "CHECKS_FAILED"  # One or more CRITICAL checks failed
    RUN_ERROR = "RUN_ERROR"  # System, schema mismatch, or runtime unhandled exception

    def to_int(self) -> int:
        """Convert this exit code into a numeric POSIX/CLI exit code (0, 1, or 2)."""
        return exit_code_to_int(self)


_EXIT_CODE_TO_INT: dict[ExitCode, int] = {
    ExitCode.OK: 0,
    ExitCode.CHECKS_FAILED: 1,
    ExitCode.RUN_ERROR: 2,
}


def exit_code_to_int(code: ExitCode) -> int:
    """Map an ExitCode member to its numeric CLI/process exit code."""
    if not isinstance(code, ExitCode) or code not in _EXIT_CODE_TO_INT:
        raise ValueError(f"Unsupported ExitCode value: {code!r}")
    return _EXIT_CODE_TO_INT[code]


class ReasonCode(StrEnum):
    """Machine-readable outcome classifications for downstream telemetry and audit ledgers."""

    # -------------------------------------------------------------------------
    # FAILED: Data Quality Violations
    # -------------------------------------------------------------------------
    NULL_THRESHOLD_EXCEEDED = "NULL_THRESHOLD_EXCEEDED"
    DUPLICATES_FOUND = "DUPLICATES_FOUND"
    SCHEMA_CHANGED = "SCHEMA_CHANGED"
    DRIFT_DETECTED = "DRIFT_DETECTED"
    ROW_COUNT_OUT_OF_BOUNDS = "ROW_COUNT_OUT_OF_BOUNDS"
    COLUMN_MISSING = "COLUMN_MISSING"

    # Text, Pattern, and Reference Consistency:
    UNAPPROVED_VALUE_FOUND = (
        "UNAPPROVED_VALUE_FOUND"  # Cross-table reference check failure
    )
    SPELLING_CLUSTERS_DETECTED = (
        "SPELLING_CLUSTERS_DETECTED"  # Punctuation/case clustering variations
    )
    TYPOGRAPHICAL_NEAR_MATCH = (
        "TYPOGRAPHICAL_NEAR_MATCH"  # Pairwise Levenshtein distance flags
    )
    PATTERN_ANOMALIES_FOUND = (
        "PATTERN_ANOMALIES_FOUND"  # Formatting/special character exceptions
    )

    # -------------------------------------------------------------------------
    # ERROR: Configuration, Plugin, and Execution Failures (Operational/System Errors)
    # -------------------------------------------------------------------------
    DATASET_NOT_FOUND = "DATASET_NOT_FOUND"
    ENGINE_ERROR = "ENGINE_ERROR"
    PLUGIN_LOAD_FAILED = "PLUGIN_LOAD_FAILED"
    UNKNOWN_CHECK_TYPE = "UNKNOWN_CHECK_TYPE"
    CONFIGURATION_INVALID = "CONFIGURATION_INVALID"

    # -------------------------------------------------------------------------
    # PASSED: Informational & Lifecycle Milestones
    # -------------------------------------------------------------------------
    BASELINE_CREATED = "BASELINE_CREATED"
    EMPTY_TARGET = "EMPTY_TARGET"
