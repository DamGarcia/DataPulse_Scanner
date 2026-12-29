"""Tests for telemetry event enums, logging field enums, and audit log safety in events.py."""

from __future__ import annotations

import json
import logging
from enum import StrEnum

import pytest

from datapulse.core.events import (  # adjust import path to match package layout
    AuditLedgerEvent,
    AuditLedgerLogField,
    ClusterLogField,
    LevenshteinNearMatchEvent,
    NormalizationClusterEvent,
    NumericDriftEvent,
    PatternComplianceEvent,
    SchemaRegressionEvent,
    UniqueConstraintEvent,
    UniqueConstraintLogField,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class TestEventEnumDefinitions:
    """Verify domain event enum memberships and exact string values."""

    @pytest.mark.parametrize(
        ("enum_cls", "expected"),
        [
            (
                NumericDriftEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "COLUMN_NOT_FOUND": "column_not_found",
                    "BASELINE_MISSING": "baseline_statistic_missing",
                    "QUERY_FAILED": "query_failed",
                    "DRIFT_DETECTED": "drift_detected",
                },
            ),
            (
                LevenshteinNearMatchEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "COLUMN_NOT_FOUND": "column_not_found",
                    "CARDINALITY_THRESHOLD_EXCEEDED": "cardinality_threshold_exceeded",
                },
            ),
            (
                NormalizationClusterEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "COLUMN_NOT_FOUND": "column_not_found",
                    "VALUE_TOO_LONG": "value_too_long",
                    "CLUSTERS_DETECTED": "clusters_detected",
                },
            ),
            (
                PatternComplianceEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "COLUMN_NOT_FOUND": "column_not_found",
                    "QUERY_FAILED": "query_failed",
                    "ANOMALIES_DETECTED": "anomalies_detected",
                },
            ),
            (
                SchemaRegressionEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "QUERY_FAILED": "query_failed",
                    "DUPLICATE_COLUMN_DETECTED": "duplicate_column_detected",
                    "SCHEMA_DRIFT_DETECTED": "schema_drift_detected",
                },
            ),
            (
                UniqueConstraintEvent,
                {
                    "EVALUATION_STARTED": "evaluation_started",
                    "EVALUATION_COMPLETED": "evaluation_completed",
                    "CONFIGURATION_INVALID": "configuration_invalid",
                    "COLUMN_NOT_FOUND": "column_not_found",
                    "QUERY_FAILED": "query_failed",
                    "DUPLICATES_DETECTED": "duplicates_detected",
                },
            ),
            (
                AuditLedgerEvent,
                {
                    "MIGRATION_APPLIED": "migration_applied",
                    "MIGRATION_SKIPPED": "migration_skipped",
                    "MIGRATION_RACE_LOST": "migration_race_lost",
                    "MIGRATION_FAILED": "migration_failed",
                    "BASELINE_LOADED": "baseline_loaded",
                    "BASELINE_CREATED": "baseline_created",
                    "BASELINE_CONFLICT": "baseline_conflict",
                    "RUN_PERSISTED": "run_persisted",
                    "WRITE_FAILED": "write_failed",
                },
            ),
        ],
    )
    def test_event_members_and_values(
        self, enum_cls: type[StrEnum], expected: dict[str, str]
    ) -> None:
        actual = {member.name: member.value for member in enum_cls}
        assert actual == expected


class TestLogFieldDefinitions:
    """Verify structured logging field enum memberships and values."""

    @pytest.mark.parametrize(
        ("field_enum", "expected"),
        [
            (
                ClusterLogField,
                {
                    "COLUMN": "column",
                    "CLUSTER_COUNT": "cluster_count",
                    "UNIQUE_VALUES": "unique_values",
                    "DURATION_MS": "duration_ms",
                    "ORIGINAL_LENGTH": "original_length",
                    "SKIPPED_EMPTY_KEYS": "skipped_empty_keys",
                    "SKIPPED_OVERSIZED_VALUES": "skipped_oversized_values",
                },
            ),
            (
                UniqueConstraintLogField,
                {
                    "CHECK_NAME": "check_name",
                    "COLUMNS": "columns",
                    "RELATION": "relation",
                    "DIALECT": "dialect",
                    "TOTAL_ROWS": "total_rows",
                    "DISTINCT_ROWS": "distinct_rows",
                    "DUPLICATE_COUNT": "duplicate_count",
                    "MAX_ALLOWED_DUPLICATES": "max_allowed_duplicates",
                    "SAMPLE_COUNT": "sample_count",
                    "DURATION_MS": "duration_ms",
                    "ERROR_TYPE": "error_type",
                },
            ),
            (
                AuditLedgerLogField,
                {
                    "RUN_ID": "run_id",
                    "DATASET": "dataset",
                    "SUITE": "suite",
                    "SCHEMA_VERSION": "schema_version",
                    "DATABASE_PATH": "database_path",
                    "FOUND": "found",
                    "BASELINE_VERSION": "baseline_version",
                    "BASELINE_ORIGIN": "baseline_origin",
                    "COLUMN_COUNT": "column_count",
                    "EXIT_CODE": "exit_code",
                    "FINDING_COUNT": "finding_count",
                    "DRIFT_EVENT_COUNT": "drift_event_count",
                    "DURATION_MS": "duration_ms",
                    "ERROR_TYPE": "error_type",
                },
            ),
        ],
    )
    def test_log_field_members_and_values(
        self, field_enum: type[StrEnum], expected: dict[str, str]
    ) -> None:
        actual = {member.name: member.value for member in field_enum}
        assert actual == expected


class TestStrEnumAndJsonSerialization:
    """Verify application-level JSON serialization contracts for event and field enums."""

    def test_event_and_field_payload_serializes_directly_to_json(self) -> None:
        payload = {
            "event": AuditLedgerEvent.RUN_PERSISTED,
            AuditLedgerLogField.RUN_ID: "run-123",
            AuditLedgerLogField.FINDING_COUNT: 2,
        }

        serialized = json.dumps(payload)
        decoded = json.loads(serialized)

        assert decoded == {
            "event": "run_persisted",
            "run_id": "run-123",
            "finding_count": 2,
        }


class TestAuditLoggingReservedFieldSafety:
    """Verify AuditLedgerLogField values do not collide with standard LogRecord attributes."""

    _STANDARD_LOG_RECORD_ATTRS = frozenset(
        logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        ).__dict__.keys()
    )

    def test_no_audit_log_field_collides_with_log_record_attributes(self) -> None:
        collisions = {
            field.name: field.value
            for field in AuditLedgerLogField
            if field.value in self._STANDARD_LOG_RECORD_ATTRS
        }
        assert collisions == {}

    def test_emitting_all_audit_log_fields_via_logger_succeeds(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        logger = logging.getLogger("datapulse.audit.test")
        extra = {
            field.value: f"val_{field.name.lower()}" for field in AuditLedgerLogField
        }

        with caplog.at_level(logging.INFO, logger=logger.name):
            logger.info(AuditLedgerEvent.RUN_PERSISTED, extra=extra)

        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.getMessage() == "run_persisted"
        for field in AuditLedgerLogField:
            assert getattr(record, field.value) == f"val_{field.name.lower()}"
