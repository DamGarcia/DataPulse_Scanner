"""Tests for comparing distinct target field values with approved baselines."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from datapulse.checks.cross_table_comparison import (
    CrossTableComparisonCheck,
    _quote_for_dialect,
)
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, derive_exit_code
from datapulse.core.check_telemetry import DIAGNOSTIC_KEYS, RESERVED_METRIC_KEYS
from datapulse.core.common import CheckStatus, ExitCode, ReasonCode, Severity
from datapulse.presentation.html_report_generator import HtmlReportGenerator
from datapulse.spec.specifications import (
    CheckSpec,
    CrossTableComparisonCheckSpec,
    PluginCheckSpec,
    TargetEnvironment,
    resolve_promotion_environments,
)
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
    duckdb_ctx,
)

BASELINE_VIEW = "baseline_view"


def _two_views(con: Any, target_sql: str, baseline_sql: str) -> None:
    create_view(con, target_sql)
    create_view(con, baseline_sql, view_name=BASELINE_VIEW)


def _field_result(metrics: dict[str, Any], field: str) -> dict[str, Any]:
    return next(
        result for result in metrics["field_results"] if result["field"] == field
    )


@pytest.fixture
def make_check(severity):
    def _make(
        *,
        baseline_table: Any = BASELINE_VIEW,
        dedup_key_fields: Any = ("id",),
        metadata_fields: Any = ("val",),
        compare_columns: Any = (),
        name: str = "cross_table_check",
        **kwargs: Any,
    ) -> CrossTableComparisonCheck:
        kwargs.setdefault("severity", severity)
        return CrossTableComparisonCheck(
            name=name,
            baseline_table=baseline_table,
            dedup_key_fields=dedup_key_fields,
            metadata_fields=metadata_fields,
            compare_columns=compare_columns,
            **kwargs,
        )

    return _make


class TestHelpers:
    def test_quotes_columns_and_relations_by_dialect(self):
        assert _quote_for_dialect("id", "duckdb") == '"id"'
        assert _quote_for_dialect("id", "databricks") == "`id`"
        assert _quote_for_dialect(
            "catalog.schema.table", "databricks", kind="relation"
        ) == ("`catalog`.`schema`.`table`")

    @pytest.mark.parametrize(
        ("environment", "expected"),
        [
            ("PROD", ("PROD",)),
            ("UAT", ("UAT", "PROD")),
            ("TEST", ("TEST", "UAT", "PROD")),
            ("DEV", ("DEV", "TEST", "UAT", "PROD")),
            (None, ()),
        ],
    )
    def test_resolves_promotion_chain(self, environment, expected):
        assert resolve_promotion_environments(environment) == expected


class TestSpecification:
    def test_constructor_defaults_and_field_deduplication(self, make_check):
        check = make_check(
            dedup_key_fields=iter(["id"]),
            metadata_fields=("name", "site"),
            compare_columns=("site", "amount"),
        )

        assert check.dedup_key_fields == ("id",)
        assert check.metadata_fields == ("name", "site")
        assert check.compare_columns == ("name", "site", "amount")
        assert check.fuzzy_tolerance == 0.8
        assert check.max_sample_values == 25

    def test_builds_check_from_spec(self):
        spec = CrossTableComparisonCheckSpec(
            type="cross_table_comparison",
            name="parity_check",
            baseline_table="stability_summary_results",
            dedup_key_fields=("id",),
            metadata_fields=("name",),
            compare_columns=("amount",),
            fuzzy_tolerance=0.9,
            max_sample_values=5,
        )

        check = CrossTableComparisonCheck.from_spec(spec)

        assert check.name == "parity_check"
        assert check.compare_columns == ("name", "amount")
        assert check.fuzzy_tolerance == 0.9
        assert check.max_sample_values == 5

    def test_spec_requires_key_and_metadata_fields(self):
        with pytest.raises(ValidationError):
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="invalid",
                baseline_table="baseline",
                dedup_key_fields=(),
                metadata_fields=("value",),
            )
        with pytest.raises(ValidationError):
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="invalid",
                baseline_table="baseline",
                dedup_key_fields=("id",),
                metadata_fields=(),
            )

    def test_spec_rejects_overlapping_fields(self):
        with pytest.raises(ValidationError, match="overlap"):
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="invalid",
                baseline_table="baseline",
                dedup_key_fields=("id",),
                metadata_fields=("id",),
            )

    def test_rejects_wrong_spec_and_unexpected_dependencies(self):
        with pytest.raises(TypeError, match="expects CrossTableComparisonCheckSpec"):
            CrossTableComparisonCheck.from_spec(
                PluginCheckSpec(type="custom", name="custom")
            )
        spec = CrossTableComparisonCheckSpec(
            type="cross_table_comparison",
            name="parity_check",
            baseline_table="baseline",
            dedup_key_fields=("id",),
            metadata_fields=("value",),
        )
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            CrossTableComparisonCheck.from_spec(spec, extra_dep=True)

    def test_discriminated_spec_converts_to_check(self):
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "cross_table_comparison",
                "name": "parity_check",
                "baseline_table": "baseline",
                "dedup_key_fields": ["id"],
                "metadata_fields": ["value"],
            }
        )

        assert isinstance(spec, CrossTableComparisonCheckSpec)
        assert CrossTableComparisonCheck.from_spec(spec).compare_columns == ("value",)


class TestPreCheck:
    def test_missing_target_columns_fail_before_comparison(self, con, make_check):
        _two_views(
            con,
            "SELECT 'present' AS val",
            "SELECT 1 AS id, 'present' AS val",
        )

        result = make_check(
            dedup_key_fields=("id",), metadata_fields=("val", "missing")
        ).evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == ["id", "missing"]
        assert result.metrics["error_details"]["available_columns"] == ["val"]
        assert result.metrics["failed_stage"] == "pre_check"

    def test_missing_baseline_columns_fail_before_comparison(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'present' AS val",
            "SELECT 'present' AS val",
        )

        result = make_check().evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == ["id"]
        assert result.metrics["error_details"]["available_columns"] == ["val"]
        assert result.metrics["error_details"]["relation"] == BASELINE_VIEW
        assert result.metrics["failed_stage"] == "pre_check"

    def test_requires_existing_baseline(self, con, make_check):
        create_view(con, "SELECT 1 AS id, 'value' AS val")

        with pytest.raises(CheckConfigurationError, match="missing_baseline"):
            make_check(baseline_table="missing_baseline").pre_check(duckdb_ctx(con))

    def test_uses_resolved_duckdb_catalog_relation(self, make_check):
        connection = MockConnection(describe_rows=[("dedup_key",), ("vendor",)])
        context = build_runtime_context(connection)
        context = type(context)(
            engine=context.engine,
            virtual_table_identifier=context.virtual_table_identifier,
            suite_specification=context.suite_specification,
            dataset_identifier=context.dataset_identifier,
            dialect=context.dialect,
            approved_relation="src_stability_results_123456789abc.main.stability_results",
        )

        make_check(
            baseline_table="DuckDB_TestDB.main.stability_results",
            dedup_key_fields=("dedup_key",),
            metadata_fields=("vendor",),
        ).pre_check(context)

        describe_queries = [
            query
            for query in connection.executed_queries
            if "DESCRIBE" in query.upper()
        ]
        assert describe_queries == [
            'DESCRIBE "src_stability_results_123456789abc"."main"."stability_results"'
        ]

    @pytest.mark.parametrize(
        ("dialect", "quote"),
        [("duckdb", '"'), ("databricks", "`")],
    )
    def test_describes_baseline_using_dialect_quoting(self, dialect, quote, make_check):
        connection = MockConnection(describe_rows=[("id",), ("val",)])
        context = build_runtime_context(
            connection, DIALECT_VIEW_NAMES[dialect], dialect=dialect
        )
        relation = "catalog.schema.baseline" if dialect == "databricks" else "baseline"

        make_check(baseline_table=relation).pre_check(context)

        describe_queries = [
            query
            for query in connection.executed_queries
            if "DESCRIBE" in query.upper()
        ]
        assert describe_queries
        assert quote in describe_queries[0]


class TestValueComparison:
    def test_all_column_mode_compares_shared_columns_and_reports_unmatched(
        self, con, make_check
    ):
        _two_views(
            con,
            "SELECT 1 AS id, 'same' AS val, 'new' AS additional, 'x' AS target_only",
            "SELECT 1 AS id, 'same' AS val, 'old' AS additional, 'x' AS approved_only",
        )
        result = make_check(compare_all_columns=True).evaluate(duckdb_ctx(con))

        assert result.status == CheckStatus.FAILED
        assert result.metrics["target_only_columns"] == ["target_only"]
        assert result.metrics["approved_only_columns"] == ["approved_only"]
        assert _field_result(result.metrics, "additional")["status"] == "FAIL"
        report = HtmlReportGenerator("suite", "target").generate([result], 1)
        assert "Target columns not compared: target_only" in report
        assert "Approved columns not compared: approved_only" in report

    def test_all_column_mode_errors_when_no_values_can_be_compared(
        self, con, make_check
    ):
        _two_views(
            con,
            "SELECT NULL::INTEGER AS id, NULL::VARCHAR AS val",
            "SELECT 1 AS id, 'value' AS val",
        )
        result = make_check(compare_all_columns=True).evaluate(duckdb_ctx(con))

        assert result.status == CheckStatus.ERROR
        assert "comparable non-null values" in result.message

    def test_all_column_mode_uses_configured_id_for_findings(self, con, make_check):
        _two_views(
            con,
            "SELECT 12 AS era_document_id, 'new' AS val",
            "SELECT 12 AS era_document_id, 'old' AS val",
        )
        result = make_check(
            dedup_key_fields=("era_document_id",), compare_all_columns=True
        ).evaluate(duckdb_ctx(con))

        assert _field_result(result.metrics, "val")["request_ids"] == ["12"]

    def test_matches_distinct_sets_independently_of_row_keys(self, con, make_check):
        _two_views(
            con,
            "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS t(id, val)",
            "SELECT * FROM (VALUES (1, 'b'), (2, 'a')) AS t(id, val)",
        )

        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert _field_result(metrics, "val")["exact_matches"] == 2
        assert _field_result(metrics, "val")["status"] == "PASS"

    def test_classifies_exact_fuzzy_and_unmatched_values(self, con, make_check):
        _two_views(
            con,
            """
            SELECT * FROM (VALUES
                ('req-1', 'key-1', 'Acme'),
                ('req-2', 'key-1', 'Acme Corp'),
                ('req-3', 'key-1', 'Zebra')
            ) AS t(request_id, dedup_key, val)
            """,
            """
            SELECT * FROM (VALUES
                ('base-1', 'key-1', 'Acme'),
                ('base-2', 'key-1', 'Acme Corps')
            ) AS t(request_id, dedup_key, val)
            """,
        )

        status, reason, _, metrics = make_check(
            dedup_key_fields=("dedup_key",)
        ).run_check(duckdb_ctx(con))
        value_result = _field_result(metrics, "val")

        assert (status, reason) == (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
        )
        assert value_result["exact_matches"] == 1
        assert value_result["fuzzy_matches"] == 1
        assert value_result["new_values"] == 1
        assert value_result["status"] == "FAIL"
        assert value_result["details"]["fuzzy"][0]["score"] >= 80
        assert value_result["details"]["fuzzy"][0]["request_ids"] == ["req-2"]
        assert value_result["details"]["new"][0]["request_ids"] == ["req-3"]

    def test_fuzzy_only_values_warn_without_failing_check(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'Acme Corp' AS val",
            "SELECT 1 AS id, 'Acme Corps' AS val",
        )

        status, reason, _, metrics = make_check().run_check(duckdb_ctx(con))

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert _field_result(metrics, "val")["status"] == "WARN"
        assert metrics["status_counts"]["WARN"] == 1

    def test_additional_comparison_columns_are_checked(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'same' AS val, '42 mg' AS amount",
            "SELECT 1 AS id, 'same' AS val, '99 ml' AS amount",
        )

        status, _, _, metrics = make_check(compare_columns=("amount",)).run_check(
            duckdb_ctx(con)
        )

        assert status is CheckStatus.FAILED
        assert _field_result(metrics, "amount")["field_type"] == "COMPARE"
        assert _field_result(metrics, "amount")["status"] == "FAIL"

    def test_missing_fields_skip_and_standalone_formatting_warns(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'Bad  Value' AS val",
            "SELECT 1 AS id, NULL::VARCHAR AS val WHERE FALSE",
        )

        status, reason, _, metrics = make_check(
            metadata_fields=("val", "missing_field")
        ).run_check(duckdb_ctx(con))
        results = {item["field"]: item for item in metrics["field_results"]}

        assert (status, reason) == (CheckStatus.PASSED, None)
        assert results["missing_field"]["status"] == "SKIP"
        assert results["val"]["status"] == "WARN"
        assert (
            "Contains double space" in results["val"]["details"]["new"][0]["diagnosis"]
        )

    def test_reports_baseline_context_and_promotion_relations(self, make_check):
        connection = MockConnection(
            describe_rows=[("id",), ("val",)],
            rows=[("value",)],
        )
        context = build_runtime_context(
            connection,
            DIALECT_VIEW_NAMES["databricks"],
            dialect="databricks",
        )
        catalogs: dict[TargetEnvironment, str] = {
            "DEV": "dev_cat",
            "TEST": "test_cat",
            "UAT": "uat_cat",
            "PROD": "prod_cat",
        }

        status, _, _, metrics = make_check(
            target_environment="UAT",
            environment_catalogs=catalogs,
            baseline_schema="l3",
        ).run_check(context)

        assert status is CheckStatus.PASSED
        assert metrics["environments_evaluated"] == ["UAT", "PROD"]
        joined_queries = "\n".join(connection.executed_queries)
        assert "`uat_cat`.`l3`.`baseline_view`" in joined_queries
        assert "`prod_cat`.`l3`.`baseline_view`" in joined_queries
        assert "CAST(`val` AS STRING)" in joined_queries
        assert "CAST(`val` AS VARCHAR)" not in joined_queries

    def test_distinct_query_errors_are_reported(self, make_check):
        connection = MockConnection(
            describe_rows=[("id",), ("val",)],
            run_error=RuntimeError("query failed"),
        )
        context = build_runtime_context(connection, DIALECT_VIEW_NAMES["duckdb"])

        with pytest.raises(
            CheckExecutionError, match="Failed to retrieve distinct values"
        ):
            make_check().run_check(context)


class TestEvaluation:
    def test_failure_result_and_warning_severity(self, con, make_check, severity):
        _two_views(
            con,
            "SELECT 1 AS id, 'Zebra' AS val",
            "SELECT 1 AS id, 'Acme' AS val",
        )

        result = make_check(severity=Severity.WARNING).evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.UNAPPROVED_VALUE_FOUND,
        )
        assert result.is_blocking is False
        assert derive_exit_code([result]) is ExitCode.OK

    def test_missing_baseline_becomes_configuration_error(self, con, make_check):
        create_view(con, "SELECT 1 AS id, 'value' AS val")

        result = make_check(baseline_table="missing_baseline").evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )
        assert result.metrics["failed_stage"] == "pre_check"

    def test_metrics_round_trip_without_reserved_keys(self, con, make_check):
        _two_views(
            con,
            "SELECT 1 AS id, 'same' AS val",
            "SELECT 1 AS id, 'same' AS val",
        )
        context = duckdb_ctx(con)
        check = make_check()
        metrics = check.run_check(context)[3]

        assert not set(metrics) & RESERVED_METRIC_KEYS
        assert not set(metrics) & DIAGNOSTIC_KEYS

        result = check.evaluate(context)
        assert set(result.metrics["stage_timings_ms"]) == {
            "pre_check",
            "run_check",
            "post_check",
        }
        assert CheckResult.model_validate_json(result.model_dump_json()) == result
