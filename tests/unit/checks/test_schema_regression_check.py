"""Unit tests for schema regression detection, baseline comparison, and lifecycle contracts.

Verifies:
    - Column-name normalization, string conversion, and case folding.
    - Schema diff detection for missing, added, and type-mismatched columns.
    - Separation of missing columns from type mismatches.
    - Preservation of baseline and runtime column ordering in schema differences.
    - Default configuration, custom names, severity, and added-column behavior.
    - Constructor validation of baseline dependencies, names, and severity values.
    - Construction from declarative SchemaRegressionCheckSpec configurations.
    - Specification type enforcement, default propagation, and unexpected dependency rejection.
    - Discriminated specification parsing and rejection of invalid configuration fields.
    - Dialect-specific relation identifier validation for DuckDB and Databricks.
    - Confirmation that pre-check validation does not execute engine queries.
    - Configuration error logging and unsafe or incorrectly qualified identifier rejection.
    - Detection of matching schemas, missing columns, type mismatches, and added columns.
    - Case-insensitive column comparison and normalized duplicate-column detection.
    - Missing-column failure precedence over type-mismatch classification.
    - Configurable tolerance or rejection of added runtime columns.
    - Baseline version propagation and preservation of baseline immutability.
    - Consistent drift metrics and event emission across passing and failing outcomes.
    - Dialect-specific schema inspection through DuckDB and Databricks metadata queries.
    - Schema lookup failure handling and query-failure event logging.
    - Post-check pass-through behavior and result identity preservation.
    - Lifecycle outcome mapping for configuration, execution, and post-check failures.
    - Failed-stage telemetry and short-circuiting after pre-check failures.
    - Rejection of invalid post-check return types and classification of post-check exceptions.
    - Stage timing completeness, reserved metric isolation, and JSON serialization round-trips.
    - Severity-based blocking behavior and pipeline exit-code derivation.
    - End-to-end DuckDB detection of dropped, retyped, added, and mixed-case columns.
    - Real-engine schema matching, added-column tolerance, and missing-dataset error handling.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,protected-access,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import pytest
from duckdb import DuckDBPyConnection
from pydantic import TypeAdapter, ValidationError

from datapulse.checks.schema_regression import SchemaRegressionCheck
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.core.events import SchemaRegressionEvent
from datapulse.core.schema_baseline import (
    BaselineOrigin,
    ColumnSchema,
    SchemaBaseline,
)
from datapulse.core.sql_utils import normalize_dtype
from datapulse.spec.specifications import (
    CheckSpec,
    PluginCheckSpec,
    SchemaRegressionCheckSpec,
)
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    FakeSparkSession,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
)

BASELINE_COLUMNS = {"id": "BIGINT", "name": "VARCHAR"}
MATCHING_VIEW_SQL = "SELECT 1::BIGINT AS id, 'a'::VARCHAR AS name"
DATABRICKS_RELATION = "main.default.orders"


def _events_from_caplog(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [
        record.__dict__.get("event")
        for record in caplog.records
        if "event" in record.__dict__
    ]


# ----------------------------------------------------------------------------
# Helpers and fixtures
# ----------------------------------------------------------------------------
def _duckdb_ctx(con: Any, *, view_name: str = "target_view"):
    return build_runtime_context(engine=con, view_name=view_name, dialect="duckdb")


def _databricks_ctx(con: Any, *, view_name: str = DATABRICKS_RELATION):
    return build_runtime_context(con, view_name, dialect="databricks")


def _baseline(
    columns: dict[str, str] | None = None,
    version: int = 1,
) -> SchemaBaseline:
    """Build a real, validated SchemaBaseline from a {name: dtype} mapping."""
    source = BASELINE_COLUMNS if columns is None else columns
    return SchemaBaseline(
        dataset_name="orders",
        environment="DEV",
        catalog="LOCAL",
        version=version,
        origin=BaselineOrigin.EXPLICIT_UPDATE,
        columns=tuple(ColumnSchema(name=n, dtype=d) for n, d in source.items()),
        created_at=datetime.now(UTC),
        created_by="test-suite",
    )


@pytest.fixture
def make_check(severity: Severity):
    """Factory so each test states only the configuration it needs."""

    def _make(
        *,
        columns: dict[str, str] | None = None,
        version: int = 1,
        allow_added_columns: bool = True,
        name: str = "schema_regression_audit",
    ) -> SchemaRegressionCheck:
        return SchemaRegressionCheck(
            schema_baseline=_baseline(columns, version),
            allow_added_columns=allow_added_columns,
            severity=severity,
            name=name,
        )

    return _make


def _spec(**overrides: Any) -> SchemaRegressionCheckSpec:
    fields: dict[str, Any] = {
        "type": "schema_regression",
        "name": "schema_spec_check",
        "allow_added_columns": False,
    }
    fields.update(overrides)
    return SchemaRegressionCheckSpec(**fields)


class _RaisingPostCheck(SchemaRegressionCheck):
    """Simulates an enrichment hook that blows up after a successful run_check."""

    def post_check(self, context, result):
        raise RuntimeError("enrichment backend unavailable")


class _WrongTypePostCheck(SchemaRegressionCheck):
    """Simulates a hook violating the post_check() -> CheckResult contract."""

    def post_check(self, context, result):  # pyright: ignore[reportIncompatibleMethodOverride]
        return "not-a-check-result"  # type: ignore[return-value]


# ============================================================================
#   Pure helpers
# ============================================================================
class TestHelperFunctions:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("ID", "id"),
            ("MiXed_Case", "mixed_case"),
            ("already", "already"),
            (42, "42"),
        ],
    )
    def test_normalize_column_name_lowercases_and_stringifies(self, raw, expected):
        assert SchemaRegressionCheck._normalize_column_name(raw) == expected

    def test_diff_schemas_identical_returns_empty_results(self):
        missing, mismatches, added = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"id": "bigint"},
            runtime_columns={"id": "bigint"},
        )
        assert (missing, mismatches, added) == ([], {}, [])

    def test_diff_schemas_reports_missing_columns(self):
        missing, mismatches, added = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"id": "bigint", "name": "varchar"},
            runtime_columns={"id": "bigint"},
        )
        assert missing == ["name"]
        assert mismatches == {}
        assert added == []

    def test_diff_schemas_reports_type_mismatch_with_expected_and_observed(self):
        _, mismatches, _ = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"id": "bigint"},
            runtime_columns={"id": "varchar"},
        )
        assert mismatches == {"id": {"expected": "bigint", "observed": "varchar"}}

    def test_diff_schemas_reports_added_columns(self):
        _, _, added = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"id": "bigint"},
            runtime_columns={"id": "bigint", "extra": "varchar"},
        )
        assert added == ["extra"]

    def test_diff_schemas_missing_column_is_not_also_a_type_mismatch(self):
        missing, mismatches, _ = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"id": "bigint"},
            runtime_columns={},
        )
        assert missing == ["id"]
        assert mismatches == {}

    def test_diff_schemas_preserves_source_ordering(self):
        missing, _, added = SchemaRegressionCheck._diff_schemas(
            baseline_columns={"c": "x", "a": "x", "b": "x"},
            runtime_columns={"z": "x", "y": "x"},
        )
        assert missing == ["c", "a", "b"]
        assert added == ["z", "y"]


# ============================================================================
#   Construction
# ============================================================================
class TestConstruction:
    def test_defaults(self):
        baseline = _baseline()
        check = SchemaRegressionCheck(schema_baseline=baseline)
        assert check.name == "schema_regression_check"
        assert check.severity == Severity.CRITICAL
        assert check.allow_added_columns is True
        assert check.schema_baseline is baseline

    def test_custom_name_and_severity(self, severity: Severity):
        check = SchemaRegressionCheck(
            schema_baseline=_baseline(),
            name="custom_schema_check",
            severity=severity,
        )
        assert (check.name, check.severity) == ("custom_schema_check", severity)

    def test_name_is_stripped(self):
        check = SchemaRegressionCheck(schema_baseline=_baseline(), name="  padded  ")
        assert check.name == "padded"

    @pytest.mark.parametrize("allow", [True, False])
    def test_stores_allow_added_columns(self, allow: bool):
        check = SchemaRegressionCheck(
            schema_baseline=_baseline(),
            allow_added_columns=allow,
        )
        assert check.allow_added_columns is allow

    def test_rejects_none_baseline(self):
        with pytest.raises(ValueError, match="requires a non-None 'schema_baseline'"):
            SchemaRegressionCheck(schema_baseline=None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["", "   "])
    def test_rejects_blank_name(self, name: Literal[""] | Literal["   "]):
        with pytest.raises(ValueError, match="cannot be empty"):
            SchemaRegressionCheck(schema_baseline=_baseline(), name=name)

    def test_rejects_non_severity_value(self):
        with pytest.raises(TypeError, match="Severity"):
            SchemaRegressionCheck(
                schema_baseline=_baseline(),
                severity="CRITICAL",  # type: ignore[arg-type]
            )


# ============================================================================
#   from_spec
# ============================================================================
class TestFromSpec:
    def test_builds_check_from_spec(self):
        baseline = _baseline()
        check = SchemaRegressionCheck.from_spec(_spec(), schema_baseline=baseline)
        assert check.name == "schema_spec_check"
        assert check.allow_added_columns is False
        assert check.schema_baseline is baseline

    def test_propagates_severity(self):
        check = SchemaRegressionCheck.from_spec(
            _spec(severity=Severity.WARNING),
            schema_baseline=_baseline(),
        )
        assert check.severity is Severity.WARNING

    def test_spec_defaults_flow_into_check(self):
        spec = SchemaRegressionCheckSpec(type="schema_regression", name="defaults")
        check = SchemaRegressionCheck.from_spec(spec, schema_baseline=_baseline())
        assert check.severity is Severity.CRITICAL
        assert check.allow_added_columns is True

    def test_rejects_non_schema_regression_spec(self):
        plugin = PluginCheckSpec(type="custom", name="plugin")
        with pytest.raises(TypeError, match="expects SchemaRegressionCheckSpec"):
            SchemaRegressionCheck.from_spec(plugin, schema_baseline=_baseline())

    def test_rejects_unexpected_runtime_dependencies(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            SchemaRegressionCheck.from_spec(
                _spec(),
                schema_baseline=_baseline(),
                extra_dep=object(),
            )

    def test_rejects_missing_baseline_dependency(self):
        with pytest.raises(ValueError, match="requires 'schema_baseline'"):
            SchemaRegressionCheck.from_spec(_spec())

    def test_rejects_explicit_none_baseline_dependency(self):
        with pytest.raises(ValueError, match="requires 'schema_baseline'"):
            SchemaRegressionCheck.from_spec(_spec(), schema_baseline=None)

    def test_spec_rejects_misspelled_option(self):
        with pytest.raises(ValidationError):
            _spec(allow_added_column=True)

    def test_dict_to_discriminated_spec_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "schema_regression",
                "name": "schema_from_dict",
                "allow_added_columns": True,
            }
        )
        assert isinstance(spec, SchemaRegressionCheckSpec)
        check = SchemaRegressionCheck.from_spec(spec, schema_baseline=_baseline())
        assert check.name == "schema_from_dict"
        assert check.allow_added_columns is True


# ============================================================================
#   pre_check
# ============================================================================
class TestPreCheck:
    @pytest.mark.parametrize("dialect", list(DIALECT_VIEW_NAMES))
    def test_passes_for_valid_identifier_per_dialect(
        self,
        make_check: Callable[..., SchemaRegressionCheck],
        dialect: Literal["duckdb", "databricks"],
    ):
        engine = (
            MockConnection()
            if dialect == "duckdb"
            else FakeSparkSession(describe_rows=[], aggregate={})
        )
        view_name = (
            DIALECT_VIEW_NAMES["duckdb"] if dialect == "duckdb" else DATABRICKS_RELATION
        )
        context = build_runtime_context(engine, view_name, dialect=dialect)
        assert make_check().pre_check(context) is None

    def test_does_not_query_the_engine(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        conn = MockConnection()
        make_check().pre_check(_duckdb_ctx(conn))
        assert conn.executed_queries == []

    def test_unsafe_identifier_raises_configuration_error_and_logs_event(
        self,
        make_check: Callable[..., SchemaRegressionCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.WARNING)
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(_duckdb_ctx(MockConnection(), view_name='bad"view'))
        assert SchemaRegressionEvent.CONFIGURATION_INVALID in _events_from_caplog(
            caplog
        )

    def test_bare_name_is_rejected_for_databricks_dialect(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        engine = FakeSparkSession(describe_rows=[], aggregate={})
        context = build_runtime_context(engine, "orders", dialect="databricks")
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(context)

    def test_qualified_name_is_rejected_for_duckdb_dialect(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(
                _duckdb_ctx(MockConnection(), view_name=DATABRICKS_RELATION)
            )


# ============================================================================
#   run_check
# ============================================================================
class TestRunCheck:
    def test_passes_when_schema_matches_baseline(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SchemaRegressionCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.INFO)
        create_view(con, MATCHING_VIEW_SQL)
        status, reason, message, metrics = make_check(version=7).run_check(
            _duckdb_ctx(con)
        )
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert "matches baseline version 7" in message
        assert metrics["baseline_version"] == 7
        assert metrics["missing_columns"] == []
        assert metrics["type_mismatches"] == {}
        assert metrics["added_columns"] == []
        events = _events_from_caplog(caplog)
        assert SchemaRegressionEvent.EVALUATION_STARTED in events
        assert SchemaRegressionEvent.EVALUATION_COMPLETED in events
        assert SchemaRegressionEvent.SCHEMA_DRIFT_DETECTED not in events

    def test_detects_missing_column(
        self,
        con: DuckDBPyConnection,
        make_check: Callable[..., SchemaRegressionCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.INFO)
        create_view(con, "SELECT 1::BIGINT AS id")
        status, reason, message, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.COLUMN_MISSING)
        assert metrics["missing_columns"] == ["name"]
        assert metrics["missing_column_count"] == 1
        assert "1 missing column(s)" in message
        events = _events_from_caplog(caplog)
        assert SchemaRegressionEvent.SCHEMA_DRIFT_DETECTED in events
        assert SchemaRegressionEvent.EVALUATION_COMPLETED in events

    def test_detects_type_mismatch(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 'x'::VARCHAR AS id, 'a'::VARCHAR AS name")
        status, reason, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.SCHEMA_CHANGED)
        assert metrics["type_mismatches"] == {
            "id": {
                "expected": normalize_dtype("BIGINT"),
                "observed": normalize_dtype("VARCHAR"),
            }
        }
        assert metrics["type_mismatch_count"] == 1

    def test_column_names_are_compared_case_insensitively(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
        check = make_check(columns={"ID": "BIGINT", "NAME": "VARCHAR"})
        status, reason, _, metrics = check.run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["missing_columns"] == []

    def test_added_columns_pass_when_allowed(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, f"{MATCHING_VIEW_SQL}, 1::BIGINT AS extra")
        status, reason, _, metrics = make_check(allow_added_columns=True).run_check(
            _duckdb_ctx(con)
        )
        assert (status, reason) == (CheckStatus.PASSED, None)
        assert metrics["added_columns"] == ["extra"]
        assert metrics["added_column_count"] == 1

    def test_added_columns_fail_when_disallowed(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, f"{MATCHING_VIEW_SQL}, 1::BIGINT AS extra")
        status, reason, message, metrics = make_check(
            allow_added_columns=False
        ).run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.SCHEMA_CHANGED)
        assert metrics["added_columns"] == ["extra"]
        assert "1 added column(s)" in message

    def test_missing_column_takes_precedence_over_type_mismatch(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 'x'::VARCHAR AS id")
        status, reason, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.COLUMN_MISSING)
        assert metrics["missing_column_count"] == 1
        assert metrics["type_mismatch_count"] == 1

    def test_single_column_baseline_with_every_runtime_column_added(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 1::BIGINT AS id, 'a'::VARCHAR AS name")
        status, reason, _, metrics = make_check(
            columns={"id": "BIGINT"}, allow_added_columns=False
        ).run_check(_duckdb_ctx(con))
        assert (status, reason) == (CheckStatus.FAILED, ReasonCode.SCHEMA_CHANGED)
        assert metrics["added_columns"] == ["name"]

    def test_rejects_duplicate_runtime_column_after_normalization_and_logs_event(
        self,
        make_check: Callable[..., SchemaRegressionCheck],
        caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.ERROR)
        conn = MockConnection(describe_rows=[("ID", "BIGINT"), ("id", "BIGINT")])
        with pytest.raises(ValueError, match="Duplicate column name"):
            make_check().run_check(_duckdb_ctx(conn))
        assert SchemaRegressionEvent.DUPLICATE_COLUMN_DETECTED in _events_from_caplog(
            caplog
        )

    def test_lookup_failure_logs_query_failed_event(
            self,
            make_check: Callable[..., SchemaRegressionCheck],
            caplog: pytest.LogCaptureFixture,
        ):
            caplog.set_level(logging.ERROR)
            conn = MockConnection(error=RuntimeError("connection lost"))
            with pytest.raises(CheckExecutionError, match="connection lost"):
                make_check().run_check(_duckdb_ctx(conn))
            assert SchemaRegressionEvent.QUERY_FAILED in _events_from_caplog(caplog)

    def test_metrics_have_consistent_shape(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
        _, _, _, metrics = make_check().run_check(_duckdb_ctx(con))
        assert set(metrics) == {
            "baseline_version",
            "missing_columns",
            "type_mismatches",
            "added_columns",
            "missing_column_count",
            "type_mismatch_count",
            "added_column_count",
            "drift_events",
        }

    def test_metrics_shape_is_identical_on_failure(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 1::BIGINT AS id")
        _, _, _, failed = make_check().run_check(_duckdb_ctx(con))
        create_view(con, MATCHING_VIEW_SQL, view_name="ok_view")
        _, _, _, passed = make_check().run_check(_duckdb_ctx(con, view_name="ok_view"))
        assert set(failed) == set(passed)

    def test_reads_schema_through_dialect_metadata_query(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        duck_conn = MockConnection(
            describe_rows=[("id", "BIGINT"), ("name", "VARCHAR")]
        )
        make_check().run_check(_duckdb_ctx(duck_conn))
        assert duck_conn.executed_queries
        assert all(
            "PRAGMA TABLE_INFO" in " ".join(q.upper().split())
            for q in duck_conn.executed_queries
        )

        spark = FakeSparkSession(
            describe_rows=[("id", "BIGINT"), ("name", "VARCHAR")],
            aggregate={},
        )
        make_check().run_check(_databricks_ctx(spark))
        assert spark.executed_queries
        assert all(
            q.lstrip().upper().startswith("DESCRIBE") for q in spark.executed_queries
        )

    def test_does_not_mutate_baseline(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 1::BIGINT AS id")
        check = make_check()
        before = check.schema_baseline.columns
        check.run_check(_duckdb_ctx(con))
        assert check.schema_baseline.columns == before


# ============================================================================
#   post_check
# ============================================================================
class TestPostCheck:
    def test_returns_result_unchanged(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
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
        make_check: Callable[..., SchemaRegressionCheck],
        severity: Severity,
    ):
        create_view(con, MATCHING_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_name == "schema_regression_audit"
        assert result.check_type == "SchemaRegressionCheck"
        assert result.severity is severity

    def test_missing_column_outcome(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 1::BIGINT AS id")
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["missing_columns"] == ["name"]

    def test_type_mismatch_outcome(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 'x'::VARCHAR AS id, 'a'::VARCHAR AS name")
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.SCHEMA_CHANGED,
        )

    def test_baseline_version_is_reported_in_result_metrics(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
        result = make_check(version=3).evaluate(_duckdb_ctx(con))
        assert result.metrics["baseline_version"] == 3

    def test_invalid_identifier_maps_to_configuration_invalid(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        conn = MockConnection()
        result = make_check().evaluate(_duckdb_ctx(conn, view_name='bad"view'))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"
        assert "Invalid check configuration" in result.message

    def test_pre_check_failure_short_circuits_before_any_query(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        conn = MockConnection()
        make_check().evaluate(_duckdb_ctx(conn, view_name='bad"view'))
        assert conn.executed_queries == []

    def test_duplicate_runtime_columns_map_to_engine_error(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        conn = MockConnection(describe_rows=[("ID", "BIGINT"), ("id", "BIGINT")])
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_schema_lookup_failure_maps_to_engine_error(
        self, make_check: Callable[..., SchemaRegressionCheck]
    ):
        conn = MockConnection(error=RuntimeError("connection lost"))
        result = make_check().evaluate(_duckdb_ctx(conn))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"

    def test_post_check_exception_maps_to_engine_error(self, con: DuckDBPyConnection):
        create_view(con, MATCHING_VIEW_SQL)
        result = _RaisingPostCheck(schema_baseline=_baseline()).evaluate(
            _duckdb_ctx(con)
        )
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "post_check"

    def test_post_check_non_result_maps_to_engine_error(self, con: DuckDBPyConnection):
        create_view(con, MATCHING_VIEW_SQL)
        result = _WrongTypePostCheck(schema_baseline=_baseline()).evaluate(
            _duckdb_ctx(con)
        )
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "post_check"

    def test_telemetry_timings_json_roundtrip_and_no_reserved_key_collision(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
        check = make_check()
        raw_metrics = check.run_check(_duckdb_ctx(con))[3]
        assert not set(raw_metrics) & RESERVED_METRIC_KEYS
        assert not set(raw_metrics) & DIAGNOSTIC_KEYS

        result = check.evaluate(_duckdb_ctx(con))
        stage_timings = result.metrics["stage_timings_ms"]
        assert isinstance(stage_timings, dict)
        assert set(stage_timings.keys()) == {
            "pre_check",
            "run_check",
            "post_check",
        }
        assert CheckResult.model_validate_json(result.model_dump_json()) == result

    @pytest.mark.parametrize("sev", list(Severity))
    def test_schema_failure_blocks_only_when_critical(
        self,
        con: DuckDBPyConnection,
        sev: pytest.ParameterSet | Sequence[object] | object,
    ):
        create_view(con, "SELECT 1::BIGINT AS id")
        result = SchemaRegressionCheck(
            schema_baseline=_baseline(),
            severity=sev,
        ).evaluate(_duckdb_ctx(con))
        blocking = sev is Severity.CRITICAL
        assert result.is_blocking is blocking
        assert derive_exit_code([result]) is (
            ExitCode.CHECKS_FAILED if blocking else ExitCode.OK
        )


# ============================================================================
#   Real DuckDB integration
# ============================================================================
class TestAgainstRealDuckDB:
    def test_matching_schema_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, MATCHING_VIEW_SQL)
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["baseline_version"] == 1

    def test_dropped_column_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 'a'::VARCHAR AS name")
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )
        assert result.metrics["missing_columns"] == ["id"]

    def test_retyped_column_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, "SELECT 1::BIGINT AS id, 5::BIGINT AS name")
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.SCHEMA_CHANGED,
        )
        assert result.metrics["type_mismatches"] == {
            "name": {
                "expected": normalize_dtype("VARCHAR"),
                "observed": normalize_dtype("BIGINT"),
            }
        }

    def test_mixed_case_view_columns_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, 'SELECT 1::BIGINT AS "ID", \'a\'::VARCHAR AS "Name"')
        result = make_check().evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_added_column_tolerated_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, f"{MATCHING_VIEW_SQL}, 0.5::DOUBLE AS score")
        result = make_check(allow_added_columns=True).evaluate(_duckdb_ctx(con))
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["added_columns"] == ["score"]

    def test_added_column_rejected_against_real_duckdb(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        create_view(con, f"{MATCHING_VIEW_SQL}, 0.5::DOUBLE AS score")
        result = make_check(allow_added_columns=False).evaluate(_duckdb_ctx(con))
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.SCHEMA_CHANGED,
        )

    def test_missing_dataset_surfaces_as_engine_error_in_run_check(
        self, con: DuckDBPyConnection, make_check: Callable[..., SchemaRegressionCheck]
    ):
        result = make_check().evaluate(_duckdb_ctx(con, view_name="no_such_view"))
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )
        assert result.metrics["failed_stage"] == "run_check"
