"""This module contains the event types used for logging in the datapulse core."""

from enum import StrEnum


class NumericDriftEvent(StrEnum):
    """The event types for logging numeric drift events."""
    CHECK_STARTED = "quality_check_started"
    CHECK_COMPLETED = "quality_check_completed"
    BASELINE_MISSING = "baseline_statistic_missing"
    INVALID_IDENTIFIER = "invalid_identifier"
    QUERY_FAILED = "query_failed"
    DRIFT_DETECTED = "drift_detected"


class LevenshteinNearMatchEvent(StrEnum):
    """The event types for logging Levenshtein near match events."""
    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    CARDINALITY_THRESHOLD_EXCEEDED = "cardinality_threshold_exceeded"
    NUMERIC_VARIANT_SKIPPED = "numeric_variant_skipped"
    NEAR_MATCH_DETECTED = "near_match_detected"
    EVALUATION_FAILED = "evaluation_failed"


class ClusterLogField(StrEnum):
    """The log fields for logging cluster events.    """
    COLUMN = "column"
    CLUSTER_COUNT = "cluster_count"
    UNIQUE_VALUES = "unique_values"
    DURATION_MS = "duration_ms"
    ORIGINAL_LENGTH = "original_length"
