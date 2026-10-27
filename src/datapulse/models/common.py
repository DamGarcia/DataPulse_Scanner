"""Shared domain types, validation constraints, status codes, and datetime utilities."""

# This module encapsulates core primitive type definitions, datetime normalization
# helpers tailored for SQLite persistence, and standardized enumeration contracts
# (severities, statuses, reason codes, and CLI exit codes)

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, StringConstraints

# =====================================================================
# Domain Type Aliases & Validation Constraints
# =====================================================================

# Names that become ledger keys and CLI output: lowercase, no spaces.
Identifier = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)
]

# Column names come from user data ("Customer ID" is legal in a CSV), so no pattern.
ColumnName = Annotated[str, StringConstraints(min_length=1)]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


# Reusable type alias enforcing timezone awareness and automatic normalization to UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


def to_db_timestamp(value: datetime) -> str:
    """Convert a datetime to a string suitable for storing in SQLite."""
    # SQLite has no native datetime type, so we store datetimes as TEXT.
    # Fixed-width UTC string. SQLite sorts TEXT lexicographically, and variable
    # precision ("...00Z" vs "...00.5Z") would sort out of chronological order.
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# =====================================================================
# Domain Enumeration Contracts
# =====================================================================


class Severity(StrEnum):
    """Defines the operational impact level of a check failure."""

    # Controls whether a violation triggers a pipeline hard-fail or a non-blocking warning.
    CRITICAL = "CRITICAL"
    # Logs telemetry/alert without failing the pipeline (Exit Code 0)
    WARNING = "WARNING"


class CheckStatus(StrEnum):
    """Represents the terminal evaluation outcome of an individual data check."""

    PASSED = "PASSED"  # Rule evaluated successfully and data satisfied constraints.
    FAILED = "FAILED"  # Rule evaluated successfully, but data violated constraints.
    ERROR = "ERROR"  # Rule execution encountered a system, config, or engine failure.


class ReasonCode(StrEnum):
    """Machine-readable code describing a check outcome, execution error, or informational event."""

    # Categorized into Data Problems (FAILED),
    # Execution/Config Problems (ERROR),
    # and Informational Events (PASSED)
    # for downstream ledger reporting and observability.

    # FAILED: Data quality violation or constraint breach
    NULL_THRESHOLD_EXCEEDED = "NULL_THRESHOLD_EXCEEDED"
    DUPLICATES_FOUND = "DUPLICATES_FOUND"
    COLUMN_MISSING = "COLUMN_MISSING"
    SCHEMA_CHANGED = "SCHEMA_CHANGED"
    DRIFT_EXCEEDED = "DRIFT_EXCEEDED"

    # ERROR: Infrastructure, runtime, or configuration failure
    DATASET_NOT_FOUND = "DATASET_NOT_FOUND"
    ENGINE_ERROR = "ENGINE_ERROR"
    PLUGIN_LOAD_FAILED = "PLUGIN_LOAD_FAILED"
    UNKNOWN_CHECK_TYPE = "UNKNOWN_CHECK_TYPE"

    # PASSED: Informational lifecycle events
    BASELINE_CREATED = "BASELINE_CREATED"


class ExitCode(IntEnum):
    """POSIX-compliant process exit codes returned by the DataPulse CLI runner."""

    # Ranks severity of termination:
    # System/Run errors (2) outrank
    # check failures (1).

    # All checks passed, or only non-blocking WARNING checks failed.
    OK = 0
    # One or more CRITICAL checks failed against dataset values.
    CHECKS_FAILED = 1
    # Fatal specification, missing file, engine exception, or plugin error.
    RUN_ERROR = 2
