"""Tests for the domain-rule mode of the pattern anomaly check."""

from dataclasses import replace

import pytest
from pydantic import TypeAdapter

from datapulse.checks._domain_rule_scan import _domain_value_issues
from datapulse.checks.domain_rule_scan import DomainRuleScanCheck
from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_exceptions import CheckExecutionError
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.spec.specifications import CheckSpec, DomainRuleScanCheckSpec
from tests.unit.unit_test_utils import (
    FakeSparkSession,
    assert_check_outcome,
    build_runtime_context,
    create_view,
    duckdb_ctx,
)


def test_domain_value_rules_match_reference_anomaly_families():
    rows = [
        {
            "request_id": "r-1",
            "recorded_value": "12 mg/ml",
            "acceptance_criteria": "≥ 10 %",
            "condition": "2 / 3 and 1/2",
            "manufacturing_site_name": "North–Plant",
            "recorded_value_text": "2025-01-01",
            "test_item": "  item",
            "created_on": "2025-01-01",
            "approved_on": "2025-01-01 12:00:00",
        },
        {
            "request_id": "r-2",
            "recorded_value": "2025-01-02",
            "acceptance_criteria": ">= 10%",
            "condition": "1/2/2025",
            "manufacturing_site_name": "North-Plant",
            "recorded_value_text": "01/02/2025",
            "test_item": "item",
            "created_on": "2025-01-02 12:00:00",
            "approved_on": "2025-01-02 12:00:00",
        },
    ]

    issues = _domain_value_issues(rows, "target")
    issue_types = {issue["issue"] for issue in issues}

    assert {
        "EMBEDDED_UOM",
        "CRITERIA_FORMAT",
        "CONDITION_FORMAT",
        "SPECIAL_CHAR",
        "MULTI_SPACE",
        "DATE_FORMAT_MIX",
        "TIMESTAMP_PRECISION",
    }.issubset(issue_types)
    assert next(issue for issue in issues if issue["issue"] == "EMBEDDED_UOM")[
        "request_ids"
    ] == ["r-1"]


def test_domain_rule_spec_builds_dedicated_check():
    spec = TypeAdapter(CheckSpec).validate_python(
        {
            "type": "domain_rule_scan",
            "name": "domain_scan",
            "uom_comparison_table": "configured_units",
            "severity": "WARNING",
        }
    )

    assert isinstance(spec, DomainRuleScanCheckSpec)
    check = DomainRuleScanCheck.from_spec(spec)
    assert check.name == "domain_scan"
    assert check.uom_comparison_table == "configured_units"


@pytest.mark.parametrize(
    ("approved_relation", "expected_issue"),
    [(None, "UOM_MISMATCH"), ("approved_units", "UOM_FORMAT_VARIANT")],
)
def test_domain_rules_use_configured_or_shared_approved_relation(
    con, approved_relation, expected_issue
):
    create_view(
        con,
        """
        SELECT * FROM (VALUES
            ('r-1', 'Test A', 'Part 1', 'm g', '12 mg/ml', '≥ 10 %',
             '2 / 3 and 1/2', 'North–Plant', '2025-01-01', '2025-01-01 12:00:00'),
            ('r-2', 'Test A', 'Part 1', 'm g', 'plain', '>= 10%',
             '1/2', 'North-Plant', '2025-01-02 12:00:00', '2025-01-02 12:00:00')
        ) AS t(request_id, test_item, test_item_component, uom, recorded_value,
               acceptance_criteria, condition, manufacturing_site_name,
               created_on, approved_on)
        """,
    )
    con.execute(
        "CREATE TABLE approved_units AS "
        "SELECT 'Test A' AS test_item, 'Part 1' AS test_item_component, "
        "'mg' AS uom"
    )
    con.execute(
        "CREATE TABLE configured_units AS "
        "SELECT 'Test A' AS test_item, 'Part 1' AS test_item_component, "
        "'g' AS uom"
    )
    check = DomainRuleScanCheck(
        uom_comparison_table="configured_units",
    )

    context = replace(duckdb_ctx(con), approved_relation=approved_relation)
    result = check.evaluate(context)

    assert_check_outcome(
        result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
    )
    assert result.metrics["baseline_check_status"] == {"uom_comparison": "ran"}
    assert expected_issue in result.metrics["issue_counts"]


def test_domain_rules_use_databricks_relation_quoting():
    spark = FakeSparkSession(
        describe_rows=[("test_item", "STRING")],
        aggregate={"test_item": " padded "},
    )
    context = build_runtime_context(
        spark, "catalog.schema.target_view", dialect="databricks"
    )
    check = DomainRuleScanCheck()

    result = check.evaluate(context)

    assert_check_outcome(
        result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
    )
    assert result.metrics["issue_counts"] == {"WHITESPACE_PAD": 1}
    assert "DESCRIBE `catalog`.`schema`.`target_view`" in spark.executed_queries
    assert any(
        "FROM `catalog`.`schema`.`target_view`" in query
        for query in spark.executed_queries
    )


class TestDomainRuleContracts:
    @pytest.mark.parametrize(
        ("target_sql", "comparison_table", "comparison_sql", "expected_status"),
        [
            (
                "SELECT 'item' AS test_item",
                None,
                None,
                "skipped: comparison table is not configured",
            ),
            (
                "SELECT 'item' AS test_item",
                "comparison_units",
                None,
                "skipped: target relation is missing comparison fields",
            ),
            (
                "SELECT 'item' AS test_item, 'part' AS test_item_component, 'mg' AS uom",
                "comparison_units",
                "SELECT 'item' AS test_item",
                "skipped: comparison relation is missing comparison fields",
            ),
        ],
    )
    def test_domain_comparison_skip_reasons(
        self, con, target_sql, comparison_table, comparison_sql, expected_status
    ):
        create_view(con, target_sql)
        if comparison_sql:
            create_view(con, comparison_sql, view_name="comparison_units")
        check = DomainRuleScanCheck(
            uom_comparison_table=comparison_table,
        )

        result = check.evaluate(duckdb_ctx(con))

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.check_type == "DomainRuleScanCheck"
        assert result.metrics["baseline_check_status"] == {
            "uom_comparison": expected_status
        }

    def test_domain_findings_are_ordered_and_truncated_independent_of_ratio(self, con):
        create_view(
            con,
            """
            SELECT CAST(i AS VARCHAR) AS request_id,
                   ' item' || LPAD(CAST(i AS VARCHAR), 3, '0') || ' ' AS test_item
            FROM range(105) AS t(i)
            """,
        )
        spec = TypeAdapter(CheckSpec).validate_python(
            {
                "type": "domain_rule_scan",
                "name": "domain_scan",
            }
        )
        result = DomainRuleScanCheck.from_spec(spec).evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.PATTERN_ANOMALIES_FOUND,
        )
        assert result.message == "Detected 105 data pattern anomaly issue(s)."
        assert result.metrics["target_fields_scanned"] == ["request_id", "test_item"]
        assert result.metrics["target_rows_scanned"] == 105
        assert result.metrics["issue_count"] == 105
        assert result.metrics["issue_counts"] == {"WHITESPACE_PAD": 105}
        assert result.metrics["issues_truncated"] == 5
        issues = result.metrics["issues"]
        assert len(issues) == 100
        assert issues[0] == {
            "table": "target",
            "field": "test_item",
            "value": " item000 ",
            "issue": "WHITESPACE_PAD",
            "detail": "1 leading, 1 trailing",
            "request_ids": ["0"],
        }
        assert issues[-1]["value"] == " item099 "

    def test_domain_scan_error_is_reported_at_run_stage(self, con, monkeypatch):
        create_view(con, "SELECT 'item' AS test_item")
        check = DomainRuleScanCheck()

        def fail_query(self, query):
            raise CheckExecutionError("domain read failed")

        monkeypatch.setattr(
            QualityGateExecutionContext, "execute_sql_query", fail_query
        )
        result = check.evaluate(duckdb_ctx(con))

        assert_check_outcome(
            result, status=CheckStatus.ERROR, reason_code=ReasonCode.ENGINE_ERROR
        )
        assert result.metrics["failed_stage"] == "run_check"
        assert "domain read failed" in result.message
