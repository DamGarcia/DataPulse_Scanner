"""Unit tests for SQL uniqueness checks, duplicate detection, and lifecycle contracts.

Verifies:
    - SQL identifier validation, including valid naming patterns and unsafe input rejection.
    - Default configuration, custom names, severity, and column ordering.
    - Defensive copying of configured columns and duplicate-threshold initialization.
    - Constructor validation of empty columns, invalid identifiers,
      names, thresholds, and severity values.
    - Construction from declarative UniqueCheckSpec configurations.
    - Specification type enforcement, default propagation, and unexpected dependency rejection.
    - Discriminated specification parsing and rejection of invalid or
      misspelled configuration fields.
    - Dialect-specific relation and column validation during pre-check execution.
    - Metadata-only schema inspection without executing aggregate data scans.
    - Evaluation-started event logging and missing-column event reporting.
    - Detection and reporting of all missing columns.
    - Case-sensitive column lookup behavior.
    - Revalidation of mutated configuration and rejection of unsafe relation identifiers.
    - Empty or unavailable relation detection during pre-check execution.
    - Duplicate counting for single-column and composite-key uniqueness checks.
    - Inclusive duplicate-threshold boundaries and configurable duplicate tolerance.
    - Empty relation handling and NULL-related duplicate-count behavior.
    - Duplicate sample generation, occurrence reporting, and sample-count limits.
    - Conditional sample-query execution only when duplicates exceed the threshold.
    - Dialect-specific SQL identifier quoting for DuckDB and Databricks.
    - Consistent success metrics and failure metrics with duplicate samples.
    - Evaluation event ordering for successful and failed uniqueness checks.
    - Aggregate query failure handling, exception preservation, and structured error logging.
    - Validation of malformed aggregate results and incomplete database cursor responses.
    - Duplicate-sample query failure handling and query-failure event reporting.
    - Preservation of configured columns during check execution.
    - Post-check pass-through behavior and result identity preservation.
    - Lifecycle outcome mapping for missing columns, missing datasets,
      configuration errors, and engine failures.
    - Short-circuiting after pre-check failures and prevention of aggregate scans.
    - Post-check exception handling and rejection of invalid post-check return types.
    - Stage timing completeness, reserved metric isolation, and JSON serialization round-trips.
    - Severity-based blocking behavior and pipeline exit-code derivation.
    - End-to-end DuckDB uniqueness evaluation for single and composite keys.
    - CSV-backed uniqueness evaluation, including NULL-related duplicate behavior.
    - Databricks adapter integration for unique outcomes, duplicate detection,
      and missing-column handling.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from duckdb import DuckDBPyConnection
from pydantic import TypeAdapter, ValidationError

from datapulse.checks.unique_constraint import _MAX_DUPLICATE_SAMPLES, SqlUniqueCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.core.events import UniqueConstraintEvent, UniqueConstraintLogField
from datapulse.core.sql_utils import validate_identifier
from datapulse.spec.specifications import CheckSpec, PluginCheckSpec, UniqueCheckSpec
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    FakeSparkSession,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
)

# 3 rows, every id distinct -> total=3, distinct=3, duplicates=0
UNIQUE_VIEW_SQL = "SELECT * FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) AS t(id, name)"
# id 1 and id 2 each appear twice -> total=5, distinct(id)=3, duplicates=2
DUPLICATE_VIEW_SQL = "SELECT * FROM (VALUES (1, 'a'), (1, 'b'), (2, 'c'), (2, 'd'), (3, 'e')) AS t(id, name)"
DATABRICKS_RELATION = "main.default.orders"
DESCRIBE_ROWS = [("id", "BIGINT"), ("name", "VARCHAR")]

_AGGREGATE_EVENTS = {
    UniqueConstraintEvent.EVALUATION_STARTED.value,
    UniqueConstraintEvent.COLUMN_NOT_FOUND.value,
    UniqueConstraintEvent.DUPLICATES_DETECTED.value,
    UniqueConstraintEvent.EVALUATION_COMPLETED.value,
    UniqueConstraintEvent.QUERY_FAILED.value,
}


def _events_from_caplog(caplog: pytest.LogCaptureFixture) -> list[str]:
    # This check logs the event name as the message and puts structured fields in `extra`
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage() in _AGGREGATE_EVENTS
    ]


def _records_for(
    caplog: pytest.LogCaptureFixture, event: UniqueConstraintEvent
) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage() == event.value]


# ----------------------------------------------------------------------------
# Helpers, doubles, and fixtures
# ----------------------------------------------------------------------------
def _duckdb_ctx(con: Any, *, view_name: str = "target_view"):
    return build_runtime_context(con, view_name, dialect="duckdb")


def _databricks_ctx(con: Any, *, view_name: str = DATABRICKS_RELATION):
    return build_runtime_context(con, view_name, dialect="databricks")


def _mock_engine(
    result: tuple[Any, ...] | None = (3, 3), **overrides: Any
) -> MockConnection:
    """MockConnection whose metadata passes pre_check and whose aggregate is canned."""
    return MockConnection(result=result, describe_rows=DESCRIBE_ROWS, **overrides)


@pytest.fixture
def make_check(severity: Severity):
    """Factory so each test states only the configuration it needs."""

    def _make(
        *,
        columns: Any = ("id",),
        max_allowed_duplicates: int = 0,
        name: str = "unique_constraint_check",
    ) -> SqlUniqueCheck:
        return SqlUniqueCheck(
            columns=columns,
            severity=severity,
            name=name,
            max_allowed_duplicates=max_allowed_duplicates,
        )

    return _make


def _spec(**overrides: Any) -> UniqueCheckSpec:
    fields: dict[str, Any] = {
        "type": "unique",
        "name": "unique_spec_check",
        "columns": ("id", "name"),
        "max_allowed_duplicates": 2,
    }
    fields.update(overrides)
    return UniqueCheckSpec(**fields)


class _RaisingPostCheck(SqlUniqueCheck):
    """Simulates an enrichment hook that blows up after a successful run_check."""

    def post_check(self, context, result):
        raise RuntimeError("enrichment backend unavailable")


class _WrongTypePostCheck(SqlUniqueCheck):
    """Simulates a hook violating the post_check() -> CheckResult contract."""

    def post_check(self, context, result):  # pyright: ignore[reportIncompatibleMethodOverride]
        return "not-a-check-result"  # type: ignore[return-value]


class _SampleFailingConnection(MockConnection):
    """Aggregate query succeeds; the follow-up duplicate-sample query (HAVING) fails."""

    def execute(self, query: str, parameters: Any = None) -> MockConnection:
        if "HAVING" in query.upper():
            self.executed_queries.append(query)
            raise RuntimeError("sample query failed")
        return super().execute(query, parameters)


class _CursorlessEngine:
    """Engine whose execute() returns something with no fetchone() (broken adapter)."""

    def execute(self, query: str) -> object:
        return object()


# ============================================================================
#   Pure helpers
# ============================================================================
class TestValidateIdentifier:
    @pytest.mark.parametrize("identifier", ["id", "_hidden", "col_1", "MixedCase"])
    def test_returns_valid_identifier_unchanged(self, identifier: str):
        assert validate_identifier(identifier) == identifier

    @pytest.mark.parametrize(
        "identifier",
        ["1abc", "a b", "a-b", 'a"b', "a;DROP TABLE t", "id\n"],
    )
    def test_rejects_unsafe_identifier(self, identifier: str):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(identifier)

    @pytest.mark.parametrize("identifier", ["", None, 5])
    def test_rejects_empty_or_non_string(self, identifier: Any):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(identifier)


# ============================================================================
#   Construction
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        check = SqlUniqueCheck(columns=["id"])
        assert check.name == "unique_constraint_check"
        assert check.severity == Severity.CRITICAL
        assert check.columns == ["id"]
        assert check.max_allowed_duplicates == 0

    def test_custom_name_and_severity(self, severity: Severity):
        check = SqlUniqueCheck(columns=["id"], name="custom_unique", severity=severity)
        assert (check.name, check.severity) == ("custom_unique", severity)

    def test_name_is_stripped(self):
        check = SqlUniqueCheck(columns=["id"], name="  padded  ")
        assert check.name == "padded"

    def test_stores_columns_in_order(self):
        check = SqlUniqueCheck(columns=("b", "a", "c"))
        assert check.columns == ["b", "a", "c"]

    def test_columns_are_copied_not_aliased(self):
        source = ["id"]
        check = SqlUniqueCheck(columns=source)
        source.append("injected")
        assert check.columns == ["id"]

    @pytest.mark.parametrize("threshold", [0, 1, 250])
    def test_stores_max_allowed_duplicates(self, threshold: int):
        check = SqlUniqueCheck(columns=["id"], max_allowed_duplicates=threshold)
        assert check.max_allowed_duplicates == threshold

    @pytest.mark.parametrize("columns", [[], ()])
    def test_rejects_empty_columns(self, columns: Any):
        with pytest.raises(ValueError, match="At least one column"):
            SqlUniqueCheck(columns=columns)

    @pytest.mark.parametrize("bad", ["bad col", "a;b", "1abc", 'x"y'])
    def test_rejects_invalid_column_identifier(self, bad: str):
        with pytest.raises(ValueError):
            SqlUniqueCheck(columns=["id", bad])

    def test_rejects_negative_max_allowed_duplicates(self):
        with pytest.raises(CheckConfigurationError):
            SqlUniqueCheck(columns=["id"], max_allowed_duplicates=-1)

    @pytest.mark.parametrize("name", ["", "   "])
    def test_rejects_blank_name(self, name: Literal[""] | Literal["   "]):
        with pytest.raises(ValueError):
            SqlUniqueCheck(columns=["id"], name=name)

    def test_rejects_non_severity_value(self):
        with pytest.raises(TypeError, match="Severity"):
            SqlUniqueCheck(
                columns=["id"],
                severity="CRITICAL",  # type: ignore[arg-type]
            )


# ============================================================================
#   from_spec
# ============================================================================
class TestFromSpec:
    def test_builds_check_from_spec(self):
        check = SqlUniqueCheck.from_spec(_spec())
        assert check.name == "unique_spec_check"
        assert check.columns == ["id", "name"]
        assert check.max_allowed_duplicates == 2

    def test_propagates_severity(self):
        check = SqlUniqueCheck.from_spec(_spec(severity=Severity.WARNING))
        assert check.severity is Severity.WARNING

    def test_spec_defaults_flow_into_check(self):
        spec = UniqueCheckSpec(type="unique", name="defaults", columns=("id",))
        check = SqlUniqueCheck.from_spec(spec)
        assert check.severity is Severity.CRITICAL
        assert check.max_allowed_duplicates == 0

    def test_rejects_non_unique_spec(self):
        plugin = PluginCheckSpec(type="custom", name="plugin")
        with pytest.raises(TypeError, match="expects UniqueCheckSpec"):
            SqlUniqueCheck.from_spec(plugin)

    def test_rejects_unexpected_runtime_dependencies(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            SqlUniqueCheck.from_spec(_spec(), extra_dep=object())

    def test_spec_rejects_misspelled_option(self):
        with pytest.raises(ValidationError):
            _spec(max_allowed_duplicate=1)

    def test_spec_rejects_empty_columns(self):
        with pytest.raises(ValidationError):
            _spec(columns=())

    def test_spec_rejects_negative_threshold(self):
        with pytest.raises(ValidationError):
            _spec(max_allowed_duplicates=-1)

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "unique",
                "name": "unique_from_dict",
                "columns": ["id"],
                "max_allowed_duplicates": 1,
            }
        )
        assert isinstance(spec, UniqueCheckSpec)
        check = SqlUniqueCheck.from_spec(spec)
        assert check.name == "unique_from_dict"
        assert check.columns == ["id"]
        assert check.max_allowed_duplicates == 1


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    @pytest.mark.parametrize("dialect", list(DIALECT_VIEW_NAMES))
    def test_passes_when_columns_exist_per_dialect(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        dialect: Literal["duckdb", "databricks"],
    ):
        engine = (
            MockConnection(describe_rows=DESCRIBE_ROWS)
            if dialect == "duckdb"
            else FakeSparkSession(describe_rows=DESCRIBE_ROWS, aggregate={})
        )
        view_name = (
            DIALECT_VIEW_NAMES["duckdb"] if dialect == "duckdb" else DATABRICKS_RELATION
        )
        context = build_runtime_context(engine, view_name, dialect=dialect)
        assert make_check(columns=["id", "name"]).pre_check(context) is None

    def test_runs_only_metadata_queries_never_a_data_scan(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=DESCRIBE_ROWS)
        make_check().pre_check(_duckdb_ctx(conn))
        assert conn.executed_queries
        assert all(
            "PRAGMA TABLE_INFO" in " ".join(q.upper().split())
            for q in conn.executed_queries
        )

    def test_logs_evaluation_started_event(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.DEBUG)
        make_check().pre_check(_duckdb_ctx(MockConnection(describe_rows=DESCRIBE_ROWS)))
        assert UniqueConstraintEvent.EVALUATION_STARTED.value in _events_from_caplog(
            caplog
        )

    def test_missing_column_raises_validation_error_and_logs_event(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.WARNING)
        conn = MockConnection(describe_rows=[("id", "BIGINT")])
        with pytest.raises(CheckValidationError, match="does not exist"):
            make_check(columns=["id", "email"]).pre_check(_duckdb_ctx(conn))
        assert UniqueConstraintEvent.COLUMN_NOT_FOUND.value in _events_from_caplog(
            caplog
        )

    def test_reports_every_missing_column_not_just_the_first(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=[("id", "BIGINT")])
        with pytest.raises(CheckValidationError) as exc_info:
            make_check(columns=["id", "email", "phone"]).pre_check(_duckdb_ctx(conn))
        assert "['email', 'phone']" in exc_info.value.message

    def test_column_lookup_is_case_sensitive(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        # Characterization: SQL engines resolve "ID" and "id" identically, but this
        # pre_check compares raw strings. SchemaRegressionCheck normalizes case; this
        # check does not. Update this test if the behavior is made consistent.
        conn = MockConnection(describe_rows=[("ID", "BIGINT")])
        with pytest.raises(CheckValidationError):
            make_check(columns=["id"]).pre_check(_duckdb_ctx(conn))

    def test_unsafe_relation_raises_configuration_error_before_any_query(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=DESCRIBE_ROWS)
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(_duckdb_ctx(conn, view_name='bad"view'))
        assert conn.executed_queries == []

    def test_two_part_relation_is_rejected(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        with pytest.raises(CheckConfigurationError, match="Invalid view name"):
            make_check().pre_check(
                _duckdb_ctx(MockConnection(), view_name="schema.table")
            )

    def test_revalidates_columns_mutated_after_construction(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=DESCRIBE_ROWS)
        check = make_check()
        check.columns.append("bad col")
        with pytest.raises(ValueError):
            check.pre_check(_duckdb_ctx(conn))
        assert conn.executed_queries == []

    def test_empty_relation_raises_execution_error(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=[])
        with pytest.raises(CheckExecutionError):
            make_check().pre_check(_duckdb_ctx(conn))


# ============================================================================
#   run_check
# ============================================================================
class TestRunCheck:
    def test_passes_when_all_values_unique(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        status, reason, message, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "within threshold" in message
        assert metrics == {
            "total_rows": 3,
            "distinct_rows": 3,
            "duplicate_count": 0,
            "max_allowed_duplicates": 0,
        }

    def test_fails_when_duplicates_exceed_threshold(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        status, reason, message, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DUPLICATES_FOUND)
        assert "Detected 2 duplicate record(s)" in message
        assert "max_allowed_duplicates=0" in message
        assert (metrics["total_rows"], metrics["distinct_rows"]) == (5, 3)
        assert metrics["duplicate_count"] == 2

    @pytest.mark.parametrize(
        ("max_dups", "expected"),
        [
            (0, CheckStatus.FAILED),
            (1, CheckStatus.FAILED),
            (2, CheckStatus.PASSED),  # boundary: duplicates == threshold passes
            (3, CheckStatus.PASSED),
        ],
    )
    def test_threshold_boundary(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        max_dups: int,
        expected: CheckStatus,
    ):
        create_view(con, DUPLICATE_VIEW_SQL)  # exactly 2 duplicates
        status, _, _, _ = make_check(max_allowed_duplicates=max_dups).run_check(
            _duckdb_ctx(con)
        )
        assert status is expected

    def test_composite_key_unique_even_when_each_column_repeats(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (1, 'a'), (1, 'b'), (2, 'a')) AS t(id, name)",
        )
        composite, _, _, _ = make_check(columns=["id", "name"]).run_check(
            _duckdb_ctx(con)
        )
        by_id, _, _, _ = make_check(columns=["id"]).run_check(_duckdb_ctx(con))
        by_name, _, _, _ = make_check(columns=["name"]).run_check(_duckdb_ctx(con))
        assert composite is CheckStatus.PASSED
        assert by_id is CheckStatus.FAILED
        assert by_name is CheckStatus.FAILED

    def test_composite_key_duplicates_are_counted(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (1, 'a'), (1, 'a'), (2, 'a')) AS t(id, name)",
        )
        status, reason, message, metrics = make_check(columns=["id", "name"]).run_check(
            _duckdb_ctx(con)
        )
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DUPLICATES_FOUND)
        assert metrics["duplicate_count"] == 1
        assert "(id, name)" in message

    def test_empty_relation_passes(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, "SELECT * FROM (VALUES (1)) AS t(id) WHERE false")
        status, reason, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert (metrics["total_rows"], metrics["duplicate_count"]) == (0, 0)

    def test_single_null_is_counted_as_duplicate(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        # Characterization: COUNT(*) counts NULL rows but COUNT(DISTINCT col) skips
        # them, so one NULL yields total - distinct = 1 even though no value repeats.
        # The sample query (GROUP BY ... HAVING COUNT(*) > 1) finds no group, so the
        # check FAILS with an empty sample list. Update if NULL handling is redefined.
        create_view(con, "SELECT * FROM (VALUES (1), (NULL)) AS t(id)")
        status, reason, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.DUPLICATES_FOUND)
        assert metrics["duplicate_count"] == 1
        assert metrics["duplicate_samples"] == []

    def test_duplicate_samples_describe_the_repeated_groups(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        _, _, _, metrics = make_check().run_check(_duckdb_ctx(con))
        samples = metrics["duplicate_samples"]
        # id=3 appears once, so only the repeated ids 1 and 2 may be sampled
        assert {s["id"] for s in samples} == {1, 2}
        assert all(s["duplicate_occurrences"] == 2 for s in samples)
        assert all(isinstance(key, str) for s in samples for key in s)

    def test_duplicate_samples_are_capped_but_counts_are_not(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        # 8 duplicated groups of 2 -> 16 rows, 8 distinct, 8 duplicates
        create_view(con, "SELECT i % 8 AS id FROM range(16) t(i)")
        _, _, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert len(metrics["duplicate_samples"]) == _MAX_DUPLICATE_SAMPLES
        assert metrics["duplicate_count"] == 8

    def test_pass_issues_no_sample_query(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _mock_engine(result=(3, 3))
        make_check().run_check(_duckdb_ctx(conn))
        assert len(conn.executed_queries) == 1
        assert "HAVING" not in conn.executed_queries[0].upper()

    def test_aggregate_query_quotes_columns_for_duckdb(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _mock_engine(result=(3, 3))
        make_check(columns=["id", "name"]).run_check(_duckdb_ctx(conn))
        query = " ".join(conn.executed_queries[0].split())
        assert 'COUNT(DISTINCT ("id", "name"))' in query
        assert 'FROM "target_view"' in query

    def test_aggregate_query_quotes_with_backticks_for_databricks(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        spark = FakeSparkSession(
            describe_rows=DESCRIBE_ROWS,
            aggregate={"total_rows": 3, "distinct_rows": 3},
        )
        make_check(columns=["id"]).run_check(_databricks_ctx(spark))
        query = " ".join(spark.executed_queries[0].split())
        assert "`id`" in query
        assert "`main`.`default`.`orders`" in query
        assert '"id"' not in query

    def test_metrics_shape_differs_only_by_samples(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL, view_name="dup_view")
        create_view(con, UNIQUE_VIEW_SQL, view_name="ok_view")
        _, _, _, failed = make_check().run_check(_duckdb_ctx(con, view_name="dup_view"))
        _, _, _, passed = make_check().run_check(_duckdb_ctx(con, view_name="ok_view"))
        assert set(passed) == {
            "total_rows",
            "distinct_rows",
            "duplicate_count",
            "max_allowed_duplicates",
        }
        assert set(failed) == set(passed) | {"duplicate_samples"}

    def test_pass_logs_completed_but_not_duplicates_detected(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.INFO)
        create_view(con, UNIQUE_VIEW_SQL)
        make_check().run_check(_duckdb_ctx(con))
        events = _events_from_caplog(caplog)
        assert UniqueConstraintEvent.EVALUATION_COMPLETED.value in events
        assert UniqueConstraintEvent.DUPLICATES_DETECTED.value not in events

    def test_failure_logs_duplicates_detected_before_completed(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.INFO)
        create_view(con, DUPLICATE_VIEW_SQL)
        make_check().run_check(_duckdb_ctx(con))
        events = _events_from_caplog(caplog)
        detected = events.index(UniqueConstraintEvent.DUPLICATES_DETECTED.value)
        completed = events.index(UniqueConstraintEvent.EVALUATION_COMPLETED.value)
        assert detected < completed

    def test_query_failure_raises_execution_error_and_logs_event(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.ERROR)
        conn = _mock_engine(run_error=RuntimeError("connection lost"))
        with pytest.raises(CheckExecutionError, match="connection lost"):
            make_check().run_check(_duckdb_ctx(conn))
        records = _records_for(caplog, UniqueConstraintEvent.QUERY_FAILED)
        assert len(records) == 1
        # Only the exception class name is logged, never its text or any row data
        assert (
            getattr(records[0], UniqueConstraintLogField.ERROR_TYPE.value)
            == "RuntimeError"
        )

    def test_execution_error_is_reraised_without_double_wrapping(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _mock_engine(run_error=CheckExecutionError("adapter said no"))
        with pytest.raises(CheckExecutionError) as exc_info:
            make_check().run_check(_duckdb_ctx(conn))
        assert exc_info.value.message == "adapter said no"

    @pytest.mark.parametrize(
        ("rows", "expected_message"),
        [
            ([], "empty or incomplete"),
            ([(5,)], "empty or incomplete"),
            ([(None, None)], "NULL aggregate counts"),
            ([(5, None)], "NULL aggregate counts"),
        ],
    )
    def test_malformed_aggregate_result_raises_execution_error(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
        rows: list[tuple[Any, ...]],
        expected_message: str,
    ):
        caplog.set_level(logging.ERROR)
        conn = _mock_engine(result=None, rows=rows)
        with pytest.raises(CheckExecutionError, match=expected_message):
            make_check().run_check(_duckdb_ctx(conn))
        assert UniqueConstraintEvent.QUERY_FAILED.value in _events_from_caplog(caplog)

    def test_cursor_without_fetchone_raises_execution_error(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        with pytest.raises(CheckExecutionError, match="empty or incomplete"):
            make_check().run_check(_duckdb_ctx(_CursorlessEngine()))

    def test_sample_query_failure_raises_execution_error_and_logs_event(
        self,
        make_check: Callable[..., SqlUniqueCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.ERROR)
        conn = _SampleFailingConnection(result=(10, 8), describe_rows=DESCRIBE_ROWS)
        with pytest.raises(
            CheckExecutionError, match="Failed to retrieve duplicate samples"
        ) as exc_info:
            make_check().run_check(_duckdb_ctx(conn))
        assert "sample query failed" in exc_info.value.message
        assert UniqueConstraintEvent.QUERY_FAILED.value in _events_from_caplog(caplog)

    def test_does_not_mutate_columns(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        check = make_check(columns=["id", "name"])
        check.run_check(_duckdb_ctx(con))
        assert check.columns == ["id", "name"]


# ============================================================================
#   post_check
# ============================================================================
class TestPostCheck:
    def test_returns_result_unchanged(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        check = make_check()
        result = check.evaluate(_duckdb_ctx(con))
        assert check.post_check(_duckdb_ctx(con), result) is result


# ============================================================================
#   evaluate lifecycle, error mapping, telemetry, and severity/exit behavior
# ============================================================================
class TestEvaluateOutcomes:
    def test_pass_outcome(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        severity: Severity,
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "unique_constraint_check"
        assert result.check_type == "SqlUniqueCheck"
        assert result.severity is severity

    def test_duplicates_outcome(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DUPLICATES_FOUND,
        )
        assert result.metrics["duplicate_count"] == 2

    def test_duplicates_within_threshold_outcome(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        result = make_check(max_allowed_duplicates=2).evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_missing_column_maps_to_column_missing(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        result = make_check(columns=["id", "email"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_missing_columns_include_available_columns(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=[("id", "BIGINT")])

        result = make_check(columns=["missing_a", "id", "missing_b"]).evaluate(
            _duckdb_ctx(conn)
        )

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert result.metrics["error_details"]["available_columns"] == ["id"]
        assert len(conn.executed_queries) == 1

    def test_empty_relation_maps_to_dataset_not_found(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=[])
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.DATASET_NOT_FOUND,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_invalid_relation_maps_to_configuration_invalid(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        result = make_check().evaluate(
            _duckdb_ctx(MockConnection(), view_name='bad"view')
        )
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"
        assert "Invalid check configuration" in result.message

    def test_mutated_column_maps_to_configuration_invalid(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        check = make_check()
        check.columns.append("bad col")
        result = check.evaluate(
            _duckdb_ctx(MockConnection(describe_rows=DESCRIBE_ROWS))
        )
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_pre_check_failure_short_circuits_before_the_data_scan(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = MockConnection(describe_rows=[("id", "BIGINT")], result=(3, 3))
        make_check(columns=["missing_col"]).evaluate(_duckdb_ctx(conn))
        assert all(
            "PRAGMA TABLE_INFO" in " ".join(q.upper().split())
            for q in conn.executed_queries
        )

    def test_query_failure_maps_to_engine_error(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _mock_engine(run_error=RuntimeError("connection lost"))
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_malformed_aggregate_maps_to_engine_error(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _mock_engine(result=None, rows=[])
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_sample_query_failure_maps_to_engine_error(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        conn = _SampleFailingConnection(result=(10, 8), describe_rows=DESCRIBE_ROWS)
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_post_check_exception_maps_to_engine_error(self, con: DuckDBPyConnection):
        create_view(con, UNIQUE_VIEW_SQL)
        result = _RaisingPostCheck(columns=["id"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "post_check"

    def test_post_check_non_result_maps_to_engine_error(self, con: DuckDBPyConnection):
        create_view(con, UNIQUE_VIEW_SQL)
        result = _WrongTypePostCheck(columns=["id"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "post_check"

    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        # Failing view on purpose: duplicate_samples is the richest payload to serialize
        create_view(con, DUPLICATE_VIEW_SQL)
        check = make_check()
        raw_metrics = check.run_check(_duckdb_ctx(con))[3]
        assert not set(raw_metrics) & RESERVED_METRIC_KEYS
        assert not set(raw_metrics) & DIAGNOSTIC_KEYS

        result = check.evaluate(_duckdb_ctx(con))
        stage_timings = result.metrics["stage_timings_ms"]
        assert isinstance(stage_timings, dict)
        assert set(stage_timings.keys()) == {"pre_check", "run_check", "post_check"}
        assert CheckResult.model_validate_json(result.model_dump_json()) == result

    @pytest.mark.parametrize("sev", list(Severity))
    def test_duplicate_failure_blocks_only_when_critical(
        self, con: DuckDBPyConnection, sev: Severity
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        result = SqlUniqueCheck(columns=["id"], severity=sev).evaluate(_duckdb_ctx(con))
        blocking = sev is Severity.CRITICAL
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )


# ============================================================================
#   Real DuckDB integration
# ============================================================================
class TestAgainstRealDuckDB:
    def test_unique_column_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["duplicate_count"] == 0

    def test_duplicate_column_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DUPLICATES_FOUND,
        )
        assert result.metrics["duplicate_count"] == 2
        assert len(result.metrics["duplicate_samples"]) == 2

    def test_composite_key_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(
            con,
            "SELECT * FROM (VALUES (1, 'a'), (1, 'b'), (2, 'a')) AS t(id, name)",
        )
        result = make_check(columns=["id", "name"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_tolerated_duplicates_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, DUPLICATE_VIEW_SQL)
        result = make_check(max_allowed_duplicates=2).evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["max_allowed_duplicates"] == 2

    def test_csv_key_column_is_unique(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        sample_csv_path: Path,
    ):
        create_view(con, f"SELECT * FROM read_csv('{sample_csv_path}')")
        result = make_check(columns=["batch_id"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_csv_null_value_trips_uniqueness_on_real_duckdb(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SqlUniqueCheck],
        sample_csv_path: Path,
    ):
        # Characterization: patient_code has 2 distinct codes + 1 NULL. No value repeats,
        # yet the NULL row inflates total - distinct to 1. See the NULL note in TestRunCheck.
        create_view(con, f"SELECT * FROM read_csv('{sample_csv_path}')")
        result = make_check(columns=["patient_code"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DUPLICATES_FOUND,
        )
        assert result.metrics["duplicate_count"] == 1
        assert result.metrics["duplicate_samples"] == []

    def test_missing_column_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        create_view(con, UNIQUE_VIEW_SQL)
        result = make_check(columns=["nope"]).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_missing_dataset_surfaces_as_error_in_pre_check(
        self, con: DuckDBPyConnection, make_check: Callable[..., SqlUniqueCheck]
    ):
        result = make_check().evaluate(_duckdb_ctx(con, view_name="no_such_view"))
        assert result.status is CheckStatus.ERROR
        assert result.metrics["failed_stage"] == "pre_check"


# ============================================================================
#   Databricks dialect via FakeSparkSession
# ============================================================================
class TestDatabricksDialect:
    def test_unique_outcome_through_spark_adapter(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        spark = FakeSparkSession(
            describe_rows=DESCRIBE_ROWS,
            aggregate={"total_rows": 3, "distinct_rows": 3},
        )
        result = make_check().evaluate(_databricks_ctx(spark))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        # Metadata first (DESCRIBE), then exactly one aggregate scan
        assert spark.executed_queries[0].lstrip().upper().startswith("DESCRIBE")
        assert len(spark.executed_queries) == 2

    def test_duplicate_outcome_through_spark_adapter(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        spark = FakeSparkSession(
            describe_rows=DESCRIBE_ROWS,
            aggregate={"total_rows": 10, "distinct_rows": 8},
        )
        result = make_check().evaluate(_databricks_ctx(spark))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.DUPLICATES_FOUND,
        )
        assert result.metrics["duplicate_count"] == 2

    def test_missing_column_through_spark_adapter(
        self, make_check: Callable[..., SqlUniqueCheck]
    ):
        spark = FakeSparkSession(
            describe_rows=[("id", "BIGINT")],
            aggregate={"total_rows": 3, "distinct_rows": 3},
        )
        result = make_check(columns=["email"]).evaluate(_databricks_ctx(spark))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        # Short-circuit: only the DESCRIBE ran, no aggregate scan
        assert len(spark.executed_queries) == 1
