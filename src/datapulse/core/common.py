"""Domain enums, type constraints, and outcome classifications for the DataPulse engine.

Defines the core vocabulary for check execution states, severity gating, exit code
derivation, and granular reason codes classifying data quality defects versus engine faults.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import StringConstraints

# Standard domain type aliases used across specifications and audit ledgers
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
ColumnName = str
UtcDatetime = datetime


class CheckStatus(StrEnum):
    """Lifecycle execution status representing the final outcome of an individual check."""

    PASSED = "PASSED"  # Evaluated constraint satisfied
    FAILED = "FAILED"  # Data quality boundary breached
    ERROR = "ERROR"  # Infrastructure, missing column, or configuration crash


class Severity(StrEnum):
    """Severity tier determining CI/CD build blocking behavior on check failure."""

    INFO = "INFO"  # Recorded for observability; never blocks pipelines.
    WARNING = "WARNING"  # Generates alert notifications; non-blocking.
    CRITICAL = "CRITICAL"  # Infrastructure, missing column, or configuration crash


class ExitCode(StrEnum):
    """Operating system exit codes returned by the runner process upon completion."""

    OK = "OK"  # All checks passed or warnings only
    CHECKS_FAILED = "CHECKS_FAILED"  # One or more CRITICAL checks failed
    RUN_ERROR = "RUN_ERROR"  # System, schema mismatch, or runtime unhandled exception


class ReasonCode(StrEnum):
    """Machine-readable outcome classifications for downstream telemetry and audit ledgers."""

    # -------------------------------------------------------------------------
    # FAILED: Data Quality Violations
    # -------------------------------------------------------------------------
    NULL_THRESHOLD_EXCEEDED = "NULL_THRESHOLD_EXCEEDED"
    DUPLICATES_FOUND = "DUPLICATES_FOUND"
    SCHEMA_CHANGED = "SCHEMA_CHANGED"
    DRIFT_EXCEEDED = "DRIFT_EXCEEDED"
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
