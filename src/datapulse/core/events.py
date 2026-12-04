"""This module contains the event types used for logging in the datapulse core."""

from enum import StrEnum


class NumericDriftEvent(StrEnum):
    """The event types for numeric drift events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    BASELINE_MISSING = "baseline_statistic_missing"
    QUERY_FAILED = "query_failed"
    DRIFT_DETECTED = "drift_detected"


class LevenshteinNearMatchEvent(StrEnum):
    """The event types for Levenshtein near match events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    CARDINALITY_THRESHOLD_EXCEEDED = "cardinality_threshold_exceeded"


class NormalizationClusterEvent(StrEnum):
    """Event types for normalization cluster evaluation."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    VALUE_TOO_LONG = "value_too_long"
    CLUSTERS_DETECTED = "clusters_detected"


class ClusterLogField(StrEnum):
    """Structured logging fields for normalization clusters."""

    COLUMN = "column"
    CLUSTER_COUNT = "cluster_count"
    UNIQUE_VALUES = "unique_values"
    DURATION_MS = "duration_ms"
    ORIGINAL_LENGTH = "original_length"
    SKIPPED_EMPTY_KEYS = "skipped_empty_keys"
    SKIPPED_OVERSIZED_VALUES = "skipped_oversized_values"


class PatternComplianceEvent(StrEnum):
    """The event types for Pattern compliance events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    QUERY_FAILED = "query_failed"
    ANOMALIES_DETECTED = "anomalies_detected"


class SchemaRegressionEvent(StrEnum):
    """The event types for schema regression events."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    QUERY_FAILED = "query_failed"
    DUPLICATE_COLUMN_DETECTED = "duplicate_column_detected"
    SCHEMA_DRIFT_DETECTED = "schema_drift_detected"


class UniqueConstraintEvent(StrEnum):
    """Event types for unique constraint evaluation."""

    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    CONFIGURATION_INVALID = "configuration_invalid"
    COLUMN_NOT_FOUND = "column_not_found"
    QUERY_FAILED = "query_failed"
    DUPLICATES_DETECTED = "duplicates_detected"


class UniqueConstraintLogField(StrEnum):
    """Structured logging fields for unique constraint evaluation."""

    CHECK_NAME = "check_name"
    COLUMNS = "columns"
    RELATION = "relation"
    DIALECT = "dialect"
    TOTAL_ROWS = "total_rows"
    DISTINCT_ROWS = "distinct_rows"
    DUPLICATE_COUNT = "duplicate_count"
    MAX_ALLOWED_DUPLICATES = "max_allowed_duplicates"
    SAMPLE_COUNT = "sample_count"
    DURATION_MS = "duration_ms"
    ERROR_TYPE = "error_type"


class AuditLedgerEvent(StrEnum):
    """Event types for audit ledger persistence (migrations, baselines, run writes)."""

    MIGRATION_APPLIED = "migration_applied"
    MIGRATION_SKIPPED = "migration_skipped"
    MIGRATION_RACE_LOST = "migration_race_lost"
    MIGRATION_FAILED = "migration_failed"
    BASELINE_LOADED = "baseline_loaded"
    BASELINE_CREATED = "baseline_created"
    BASELINE_CONFLICT = "baseline_conflict"
    RUN_PERSISTED = "run_persisted"
    WRITE_FAILED = "write_failed"


class AuditLedgerLogField(StrEnum):
    """Structured logging fields for audit ledger persistence.

    Operational facts only (ids, counts, versions, timings). Finding messages and
    metrics are audit payload and must never be added here. No value may equal a
    LogRecord attribute name (name, module, message, args, ...): logging raises
    KeyError for those.
    """

    RUN_ID = "run_id"
    DATASET = "dataset"
    SUITE = "suite"
    SCHEMA_VERSION = "schema_version"
    DATABASE_PATH = "database_path"
    FOUND = "found"
    BASELINE_VERSION = "baseline_version"
    BASELINE_ORIGIN = "baseline_origin"
    COLUMN_COUNT = "column_count"
    EXIT_CODE = "exit_code"
    FINDING_COUNT = "finding_count"
    DRIFT_EVENT_COUNT = "drift_event_count"
    DURATION_MS = "duration_ms"
    ERROR_TYPE = "error_type"
