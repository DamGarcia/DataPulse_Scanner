"""Define common domain enums, type aliases, and indicators for the DataPulse engine."""

from enum import StrEnum
from typing import Annotated
from datetime import datetime
from pydantic import StringConstraints

# Standard domain type aliases used across the application
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
ColumnName = str
UtcDatetime = datetime


class CheckStatus(StrEnum):
    """Execution status representing the final outcome of an evaluation run."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    ERROR = "ERROR"


class Severity(StrEnum):
    """Severity of a check validation failure, defining CI/CD gate blocking behavior."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class ExitCode(StrEnum):
    """Operating system exit codes returned by the runner upon completion."""

    OK = "OK"
    CHECKS_FAILED = "CHECKS_FAILED"
    RUN_ERROR = "RUN_ERROR"


class ReasonCode(StrEnum):
    """Machine-readable code describing a check outcome, execution error, or informational event."""

    # Categorized into Data Problems (FAILED),
    # Execution/Config Problems (ERROR),
    # and Informational Events (PASSED)
    # for downstream ledger reporting and observability.

    # -------------------------------------------------------------
    # FAILED: Data quality violation or constraint breach
    # -------------------------------------------------------------
    NULL_THRESHOLD_EXCEEDED = "NULL_THRESHOLD_EXCEEDED"
    DUPLICATES_FOUND = "DUPLICATES_FOUND"
    COLUMN_MISSING = "COLUMN_MISSING"
    SCHEMA_CHANGED = "SCHEMA_CHANGED"
    DRIFT_EXCEEDED = "DRIFT_EXCEEDED"
    
    # Text & Pattern Engine Additions:
    UNAPPROVED_VALUE_FOUND = "UNAPPROVED_VALUE_FOUND"      # Check 1: Cross-Table Parity mismatch
    SPELLING_CLUSTERS_DETECTED = "SPELLING_CLUSTERS_DETECTED"  # Check 2: Within-table spelling inconsistency
    TYPOGRAPHICAL_NEAR_MATCH = "TYPOGRAPHICAL_NEAR_MATCH"    # Check 3: Pairwise Levenshtein distance flags
    PATTERN_ANOMALIES_FOUND = "PATTERN_ANOMALIES_FOUND"      # Check 4: Format, spacing, special character exceptions

    # -------------------------------------------------------------
    # ERROR: Infrastructure, runtime, or configuration failure
    # -------------------------------------------------------------
    DATASET_NOT_FOUND = "DATASET_NOT_FOUND"
    ENGINE_ERROR = "ENGINE_ERROR"
    PLUGIN_LOAD_FAILED = "PLUGIN_LOAD_FAILED"
    UNKNOWN_CHECK_TYPE = "UNKNOWN_CHECK_TYPE"

    # -------------------------------------------------------------
    # PASSED: Informational lifecycle events
    # -------------------------------------------------------------
    BASELINE_CREATED = "BASELINE_CREATED"
