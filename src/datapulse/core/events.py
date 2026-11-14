"""This module contains the event types used for logging in the datapulse core."""

from enum import StrEnum


class NumericDriftEvent(StrEnum):
    """The event types for numeric drift events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    BASELINE_MISSING = "baseline_statistic_missing"
    INVALID_IDENTIFIER = "invalid_identifier"
    QUERY_FAILED = "query_failed"
    DRIFT_DETECTED = "drift_detected"


class LevenshteinNearMatchEvent(StrEnum):
    """The event types for Levenshtein near match events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    CARDINALITY_THRESHOLD_EXCEEDED = "cardinality_threshold_exceeded"
    NUMERIC_VARIANT_SKIPPED = "numeric_variant_skipped"
    NEAR_MATCH_DETECTED = "near_match_detected"
    EVALUATION_FAILED = "evaluation_failed"


class ClusterLogEvent(StrEnum):
    """Event types for normalization cluster evaluation."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    COLUMN_NOT_FOUND = "column_not_found"
    VALUE_TOO_LONG = "value_too_long"
    NO_CLUSTERS_DETECTED = "no_clusters_detected"
    CLUSTERS_DETECTED = "clusters_detected"
    EVALUATION_FAILED = "evaluation_failed"


class ClusterLogField(StrEnum):
    """Structured logging fields for normalization clusters."""

    COLUMN = "column"
    CLUSTER_COUNT = "cluster_count"
    UNIQUE_VALUES = "unique_values"
    DURATION_MS = "duration_ms"
    ORIGINAL_LENGTH = "original_length"
    SKIPPED_EMPTY_KEYS = "skipped_empty_keys"
    SKIPPED_OVERSIZED_VALUES = "skipped_oversized_values"
