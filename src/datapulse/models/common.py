"""Shared domain types, validation constraints, status codes, and datetime utilities."""

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, StringConstraints

# Names that become ledger keys and CLI output: lowercase, no spaces.
Identifier = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)
]

# Column names come from user data ("Customer ID" is legal in a CSV), so no pattern.
ColumnName = Annotated[str, StringConstraints(min_length=1)]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


def to_db_timestamp(value: datetime) -> str:
    """Convert a datetime to a string suitable for storing in SQLite. The string is in UTC and has fixed width, so that it sorts correctly."""
    # SQLite has no native datetime type, so we store datetimes as TEXT.
    # Fixed-width UTC string. SQLite sorts TEXT lexicographically, and variable
    # precision ("...00Z" vs "...00.5Z") would sort out of chronological order.
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Severity(StrEnum):
    """How bad a check failure is."""

    CRITICAL = "CRITICAL"
    WARNING = "WARNING"


class CheckStatus(StrEnum):
    """The result of a check."""

    PASSED = "PASSED"
    FAILED = "FAILED"  # rule evaluated, data violated it
    ERROR = "ERROR"  # rule could not be evaluated


class ReasonCode(StrEnum):
    """Machine-readable code describing a check outcome, execution error, or informational event."""

    # FAILED: data problem
    NULL_THRESHOLD_EXCEEDED = "NULL_THRESHOLD_EXCEEDED"
    DUPLICATES_FOUND = "DUPLICATES_FOUND"
    COLUMN_MISSING = "COLUMN_MISSING"
    SCHEMA_CHANGED = "SCHEMA_CHANGED"
    DRIFT_EXCEEDED = "DRIFT_EXCEEDED"
    # ERROR: run/config problem
    DATASET_NOT_FOUND = "DATASET_NOT_FOUND"
    ENGINE_ERROR = "ENGINE_ERROR"
    PLUGIN_LOAD_FAILED = "PLUGIN_LOAD_FAILED"
    UNKNOWN_CHECK_TYPE = "UNKNOWN_CHECK_TYPE"
    # PASSED: informational only
    BASELINE_CREATED = "BASELINE_CREATED"


class ExitCode(IntEnum):
    """The exit code of a run."""

    OK = 0
    CHECKS_FAILED = 1
    RUN_ERROR = 2
