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
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, DataPatternAnomalyCheckSpec

# Strict allowlist to prevent SQL injection when interpolating table or column names
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

# Portable SQL-compatible regex constants (replacing Python-only domain_patterns helpers)
_SQL_MULTI_SPACE_PATTERN = r"\s{2,}"
_SQL_SURROUNDING_WS_PATTERN = r"^\s+|\s+$"
_SQL_SPECIAL_CHAR_PATTERN = r"[^a-zA-Z0-9\s\-_.]"
_SQL_EMBEDDED_UOM_PATTERN = r"(?i)\b\d+(\.\d+)?\s*(mg|ml|kg|g|mcg|l)\b"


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
        # Forward all optional rule flags if present on the spec rather than dropping them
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

    def _format_identifier(self, identifier: str, dialect: str) -> str:
        """Validate and quote identifiers according to the active engine dialect."""
        if (
            not identifier
            or not identifier.strip()
            or not _SAFE_IDENTIFIER_RE.match(identifier)
        ):
            raise ValueError(f"Invalid or unsafe SQL identifier: '{identifier}'")
        quote_char = "`" if dialect == "databricks" else '"'
        return ".".join(
            f"{quote_char}{part}{quote_char}" for part in identifier.split(".")
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate structural prerequisites via catalog metadata before running queries.

        Raises:
            ValueError: If the column identifier is invalid or missing from the target relation.
        """
        if not self.column or not self.column.strip():
            raise ValueError("Target column identifier cannot be empty.")

        self._format_identifier(context.view_name, context.dialect)
        self._format_identifier(self.column, context.dialect)

        # Query schema metadata via context instead of loading an in-memory DataFrame
        existing_columns = context.get_table_columns()
        if self.column not in existing_columns:
            raise ValueError(
                f"Column '{self.column}' does not exist in target relation '{context.view_name}'."
            )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute single-pass SQL pattern compliance validation against the relation."""
        safe_table = self._format_identifier(context.view_name, context.dialect)
        safe_col = self._format_identifier(self.column, context.dialect)

        # Normalize to STRING/VARCHAR so regex predicates work uniformly on numeric/date columns
        col_expr = f"CAST({safe_col} AS STRING)"
        conditions: dict[str, str] = {}

        if self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex pattern supplied for column '{self.column}'."
                ) from exc
            conditions["regex_mismatch_count"] = (
                f"NOT ({context.sql_regex_match(col_expr, self.pattern)})"
            )

        if self.check_whitespace:
            conditions["multi_spacing_count"] = context.sql_regex_match(
                col_expr, _SQL_MULTI_SPACE_PATTERN
            )
            conditions["surrounding_whitespace_count"] = context.sql_regex_match(
                col_expr, _SQL_SURROUNDING_WS_PATTERN
            )

        if self.check_special_chars:
            conditions["unexpected_special_chars"] = context.sql_regex_match(
                col_expr, _SQL_SPECIAL_CHAR_PATTERN
            )

        if self.check_embedded_uom:
            conditions["embedded_uom_count"] = context.sql_regex_match(
                col_expr, _SQL_EMBEDDED_UOM_PATTERN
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
