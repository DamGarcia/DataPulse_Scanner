"""Provides column-level data quality validation focused on structural
formatting and pattern compliance checks via dialect-agnostic SQL pushdown.
"""

from __future__ import annotations

import re
from typing import Any, Self

from datapulse.checks.domain_patterns import (
    EMBEDDED_UOM_PATTERN,
    MULTI_SPACE_PATTERN,
    SPECIAL_CHAR_PATTERN,
    SURROUNDING_WHITESPACE_PATTERN,
)
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.sql_utils import (
    quote_column,
    quote_relation,
    validate_identifier,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, DataPatternAnomalyCheckSpec


class PatternComplianceCheck(BaseCheck):
    """Evaluates column-level pattern and formatting compliance using SQL pushdown.

    Responsibilities:
    - Stage 1 (pre_check): Validate target column identifier safety and catalog presence.
    - Stage 2 (run_check): Execute single-pass SQL pattern compliance aggregations.
    - Stage 3 (post_check): Inherit standardized result enrichment from BaseCheck.
    """

    def __init__(
        self,
        name: str = "pattern_audit_check",
        severity: Severity = Severity.CRITICAL,
        *,
        column: str,
        pattern: str | None = None,
        check_whitespace: bool = True,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Initialize the pattern evaluator with configuration constraints."""
        super().__init__(name=name, severity=severity)
        self.column = column
        self.pattern = pattern
        self.check_whitespace = check_whitespace
        self.check_special_chars = check_special_chars
        self.check_embedded_uom = check_embedded_uom
        self.audit_date_formats = audit_date_formats
        self.max_anomaly_ratio = max_anomaly_ratio
        self.extra_kwargs = kwargs

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Instantiate PatternComplianceCheck from a declarative DataPatternAnomalyCheckSpec."""
        if not isinstance(spec, DataPatternAnomalyCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects DataPatternAnomalyCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            column=spec.column,
            pattern=spec.pattern,
            check_whitespace=getattr(spec, "check_whitespace", True),
            check_special_chars=getattr(spec, "check_special_chars", False),
            check_embedded_uom=getattr(spec, "check_embedded_uom", False),
            audit_date_formats=getattr(spec, "audit_date_formats", False),
            max_anomaly_ratio=spec.max_anomaly_ratio,
        )

    @staticmethod
    def _quote_for_dialect(
        identifier: str,
        dialect: str,
        *,
        is_relation: bool = False,
    ) -> str:
        """Validate via sql_utils primitives and quote for DuckDB (`"`) or Databricks (`` ` ``)."""
        if dialect != "databricks":
            return (
                quote_relation(identifier) if is_relation else quote_column(identifier)
            )

        if not isinstance(identifier, str) or not identifier.strip():
            raise CheckConfigurationError("SQL identifier cannot be empty.")

        if not is_relation:
            validated = validate_identifier(identifier, kind="column")
            return f"`{validated.replace('`', '``')}`"

        parts = identifier.split(".")
        if len(parts) not in (1, 3):
            raise CheckConfigurationError(
                f"Invalid view name: '{identifier}'. Must be a single identifier "
                "or a 3-part Unity Catalog identifier ('catalog.schema.table')."
            )
        kinds = ("view",) if len(parts) == 1 else ("catalog", "schema", "table")
        return ".".join(
            f"`{validate_identifier(part, kind=kind).replace('`', '``')}`"
            for part, kind in zip(parts, kinds, strict=True)
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate structural prerequisites via catalog metadata before running queries.

        Raises:
            CheckConfigurationError: If the column identifier is invalid or missing from the relation.
            CheckExecutionError: If catalog inspection fails or the target relation has no columns.
        """
        self._quote_for_dialect(self.column, context.dialect, is_relation=False)
        existing_columns = context.get_table_columns()
        if self.column not in existing_columns:
            raise CheckConfigurationError(
                f"Column '{self.column}' does not exist in target relation '{context.view_name}'."
            )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute single-pass SQL pattern compliance validation against the relation."""
        safe_table = self._quote_for_dialect(
            context.view_name,
            context.dialect,
            is_relation=True,
        )
        safe_col = self._quote_for_dialect(
            self.column,
            context.dialect,
            is_relation=False,
        )

        # Normalize to STRING/VARCHAR so regex predicates work uniformly on numeric/date columns
        col_expr = f"CAST({safe_col} AS STRING)"
        conditions: dict[str, str] = {}

        if self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise CheckConfigurationError(
                    f"Invalid regex pattern supplied for column '{self.column}'."
                ) from exc
            conditions["regex_mismatch_count"] = (
                f"NOT ({context.sql_regex_match(col_expr, self.pattern)})"
            )

        if self.check_whitespace:
            conditions["multi_spacing_count"] = context.sql_regex_match(
                col_expr, MULTI_SPACE_PATTERN
            )
            conditions["surrounding_whitespace_count"] = context.sql_regex_match(
                col_expr, SURROUNDING_WHITESPACE_PATTERN
            )

        if self.check_special_chars:
            conditions["unexpected_special_chars"] = context.sql_regex_match(
                col_expr, SPECIAL_CHAR_PATTERN
            )

        if self.check_embedded_uom:
            conditions["embedded_uom_count"] = context.sql_regex_match(
                col_expr, EMBEDDED_UOM_PATTERN
            )

        if self.audit_date_formats:
            # Delegate dialect-specific MM/DD/YYYY validation (try_strptime vs try_to_date)
            conditions["non_conforming_date_count"] = (
                f"NOT ({context.sql_valid_mdy_date(col_expr)})"
            )

        # Build a single-pass SELECT so multi-terabyte Databricks tables are scanned only once
        metric_selects = [f"COUNT({safe_col}) AS total_records"]
        for metric_name, predicate in conditions.items():
            metric_selects.append(
                f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({predicate}) THEN 1 ELSE 0 END), 0) AS {metric_name}"
            )

        if conditions:
            combined_predicate = " OR ".join(
                f"({pred})" for pred in conditions.values()
            )
            metric_selects.append(
                f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({combined_predicate}) THEN 1 ELSE 0 END), 0) AS affected_rows"
            )
        else:
            metric_selects.append("0 AS affected_rows")

        query = f"SELECT {', '.join(metric_selects)} FROM {safe_table}"
        result_row = context.con.execute(query).fetchone()

        total_records = int(result_row[0]) if result_row else 0
        if total_records == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{self.column}' contains no non-null values; pattern audit skipped.",
                {"total_records": 0},
            )

        anomalies: dict[str, int] = {}
        for idx, metric_name in enumerate(conditions.keys(), start=1):
            hits = int(result_row[idx])
            if hits > 0:
                anomalies[metric_name] = hits

        affected_rows = int(result_row[-1])
        total_violations = sum(anomalies.values())
        anomaly_ratio = affected_rows / total_records

        if anomaly_ratio <= self.max_anomaly_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"All records in '{self.column}' conform to configured pattern requirements.",
                {
                    "audited_rows": total_records,
                    "affected_rows": affected_rows,
                    "anomaly_ratio": round(anomaly_ratio, 4),
                },
            )

        metrics: dict[str, Any] = {
            "total_violations": total_violations,
            "affected_rows": affected_rows,
            "anomaly_ratio": round(anomaly_ratio, 4),
            "violation_breakdown": anomalies,
            "audited_rows": total_records,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
            (
                f"Detected pattern anomalies affecting "
                f"{affected_rows} of {total_records} record(s) "
                f"in column '{self.column}'."
            ),
            metrics,
        )
