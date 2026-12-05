"""Validates column-level pattern and formatting compliance via SQL pushdown."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.domain_patterns import (
    EMBEDDED_UOM_PATTERN,
    MISSING_UOM_SPACE_PATTERN,
    MULTI_SPACE_PATTERN,
    SPECIAL_CHAR_PATTERN,
    SURROUNDING_WHITESPACE_PATTERN,
)
from datapulse.core.events import PatternComplianceEvent
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_column_name,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, DataPatternAnomalyCheckSpec


def _is_strict_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return type(value).__name__.startswith(("int", "uint")) and not isinstance(
        value, float
    )


def _coerce_strict_int(value: Any, *, field_name: str) -> int:
    if value is None or not _is_strict_int(value):
        raise CheckExecutionError(
            f"Invalid aggregate value for '{field_name}': expected integer, "
            f"got {type(value).__name__}."
        )
    return int(value)


def _validate_ratio_threshold(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise CheckConfigurationError(
            "max_anomaly_ratio must be a finite numeric value between 0.0 and 1.0."
        )
    ratio = float(value)
    if not 0.0 <= ratio <= 1.0:
        raise CheckConfigurationError("max_anomaly_ratio must be between 0.0 and 1.0.")
    return ratio


def _extract_single_row(cursor: Any, expected_count: int) -> tuple[Any, ...]:
    if cursor is None or not hasattr(cursor, "fetchall"):
        raise CheckExecutionError("Query result object does not support fetchall().")

    rows = cursor.fetchall()
    if not rows:
        raise CheckExecutionError("Pattern compliance query returned no rows.")
    if len(rows) != 1:
        raise CheckExecutionError(
            f"Pattern compliance query returned {len(rows)} rows; expected 1."
        )

    row = rows[0]
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
        raise CheckExecutionError(
            "Pattern compliance query row is not a value sequence."
        )
    if len(row) != expected_count:
        raise CheckExecutionError(
            f"Pattern compliance query returned {len(row)} columns; expected {expected_count}."
        )

    return tuple(row)


class PatternComplianceCheck(BaseCheck):
    """Evaluates column-level pattern and formatting rules in a single SQL scan."""

    def __init__(
        self,
        name: str = "pattern_compliance_check",
        severity: Severity = Severity.CRITICAL,
        *,
        column: ColumnName,
        pattern: str | None = None,
        check_whitespace: bool = True,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        check_missing_uom_space: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.column: str = column
        self.pattern = pattern
        self.check_whitespace = bool(check_whitespace)
        self.check_special_chars = bool(check_special_chars)
        self.check_embedded_uom = bool(check_embedded_uom)
        self.check_missing_uom_space = bool(check_missing_uom_space)
        self.audit_date_formats = bool(audit_date_formats)
        self.max_anomaly_ratio = max_anomaly_ratio
        self._validate_configuration()

    def _validate_configuration(self, quote_char: str = '"') -> None:
        if not isinstance(self.column, str):
            raise CheckConfigurationError(
                f"Target column must be a string, got {type(self.column).__name__}."
            )
        validate_column_name(self.column)
        quote_column(self.column, strict_naming=False, quote_char=quote_char)
        self.max_anomaly_ratio = _validate_ratio_threshold(self.max_anomaly_ratio)

        pattern = self.pattern
        if pattern is not None and not isinstance(pattern, str):
            raise CheckConfigurationError(
                f"Pattern must be a string or None, got {type(pattern).__name__}."
            )
        if pattern is not None and pattern.strip():
            has_pattern = True
            try:
                re.compile(pattern)
            except re.error as exc:
                raise CheckConfigurationError(
                    f"Invalid regex pattern supplied for column '{self.column}'"
                ) from exc
        else:
            has_pattern = False

        has_flag = any(
            (
                self.check_whitespace,
                self.check_special_chars,
                self.check_embedded_uom,
                self.check_missing_uom_space,
                self.audit_date_formats,
            )
        )
        if not has_pattern and not has_flag:
            raise CheckConfigurationError(
                "At least one pattern or structural rule must be active for "
                f"column '{self.column}'."
            )

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        if not isinstance(spec, DataPatternAnomalyCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects DataPatternAnomalyCheckSpec, "
                f"got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            column=spec.column,
            pattern=spec.pattern,
            check_whitespace=spec.check_whitespace,
            check_special_chars=spec.check_special_chars,
            check_embedded_uom=spec.check_embedded_uom,
            check_missing_uom_space=spec.check_missing_uom_space,
            audit_date_formats=spec.audit_date_formats,
            max_anomaly_ratio=spec.max_anomaly_ratio,
        )

    def _build_metrics(
        self,
        *,
        audited_records: int,
        anomalous_records: int,
        anomaly_ratio: float,
        total_violations: int,
        violation_counts: dict[str, int],
    ) -> dict[str, Any]:
        return {
            "audited_records": audited_records,
            "anomalous_records": anomalous_records,
            "anomaly_ratio": anomaly_ratio,
            "max_anomaly_ratio": self.max_anomaly_ratio,
            "total_violations": total_violations,
            "violation_counts": violation_counts,
        }

    def _build_compliance_query(
        self,
        context: QualityGateExecutionContext,
        safe_table: str,
        safe_col: str,
    ) -> tuple[str, list[str]]:
        col_expr = context.sql_cast_string(safe_col)
        conditions: dict[str, str] = {}

        if self.pattern is not None and self.pattern.strip():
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
        if self.check_missing_uom_space:
            conditions["missing_uom_space_count"] = context.sql_regex_match(
                col_expr, MISSING_UOM_SPACE_PATTERN
            )
        if self.audit_date_formats:
            conditions["non_conforming_date_count"] = (
                f"NOT ({context.sql_valid_mdy_date(col_expr)})"
            )

        if not conditions:
            raise CheckConfigurationError(
                f"No active pattern conditions configured for column '{self.column}'."
            )

        metric_selects = [f"COUNT({safe_col}) AS audited_records"]
        for metric_name, predicate in conditions.items():
            metric_selects.append(
                f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({predicate}) "
                f"THEN 1 ELSE 0 END), 0) AS {metric_name}"
            )

        combined_predicate = " OR ".join(f"({pred})" for pred in conditions.values())
        metric_selects.append(
            f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({combined_predicate}) "
            f"THEN 1 ELSE 0 END), 0) AS anomalous_records"
        )

        query = f"SELECT {', '.join(metric_selects)} FROM {safe_table}"
        return query, list(conditions.keys())

    def _parse_compliance_counts(
        self,
        row: tuple[Any, ...],
        metric_names: list[str],
    ) -> tuple[int, int, int, dict[str, int]]:
        audited_records = _coerce_strict_int(row[0], field_name="audited_records")
        if audited_records < 0:
            raise CheckExecutionError(
                f"Invalid audited_records count ({audited_records}): must be non-negative."
            )

        violation_counts: dict[str, int] = {}
        for idx, metric_name in enumerate(metric_names, start=1):
            hits = _coerce_strict_int(row[idx], field_name=metric_name)
            if hits < 0 or hits > audited_records:
                raise CheckExecutionError(
                    f"Invalid count ({hits}) for '{metric_name}': "
                    f"must be between 0 and audited_records ({audited_records})."
                )
            if hits > 0:
                violation_counts[metric_name] = hits

        anomalous_records = _coerce_strict_int(row[-1], field_name="anomalous_records")
        if anomalous_records < 0 or anomalous_records > audited_records:
            raise CheckExecutionError(
                f"Invalid anomalous_records count ({anomalous_records}): "
                f"must be between 0 and audited_records ({audited_records})."
            )

        return (
            audited_records,
            anomalous_records,
            sum(violation_counts.values()),
            violation_counts,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        self.logger.debug(
            PatternComplianceEvent.EVALUATION_STARTED,
            extra={"check_name": self.name, "column": self.column},
        )
        quote_char = quote_char_for_dialect(context.dialect)
        try:
            self._validate_configuration(quote_char=quote_char)
            context.format_relation()
        except CheckConfigurationError:
            self.logger.warning(
                PatternComplianceEvent.CONFIGURATION_INVALID,
                extra={"check_name": self.name, "column": self.column},
            )
            raise

        try:
            existing_columns = context.get_table_columns()
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to inspect columns for relation '{context.view_name}'."
            ) from exc

        if self.column not in existing_columns:
            self.logger.warning(
                PatternComplianceEvent.COLUMN_NOT_FOUND,
                extra={"check_name": self.name, "column": self.column},
            )
            raise CheckValidationError(
                f"Column '{self.column}' does not exist in target relation '{context.view_name}'."
            )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        safe_table = context.format_relation()
        safe_col = quote_column(self.column, strict_naming=False, quote_char=quote_char)
        query, metric_names = self._build_compliance_query(
            context, safe_table, safe_col
        )

        try:
            cursor = context.con.execute(query)
            row = _extract_single_row(cursor, expected_count=len(metric_names) + 2)
        except CheckExecutionError:
            self.logger.error(
                PatternComplianceEvent.QUERY_FAILED,
                extra={"check_name": self.name, "column": self.column},
            )
            raise
        except Exception as exc:
            self.logger.error(
                PatternComplianceEvent.QUERY_FAILED,
                extra={"check_name": self.name, "column": self.column},
            )
            raise CheckExecutionError(
                f"Failed to execute pattern compliance query for column '{self.column}'."
            ) from exc

        (
            audited_records,
            anomalous_records,
            total_violations,
            violation_counts,
        ) = self._parse_compliance_counts(row, metric_names)

        if audited_records == 0:
            self.logger.info(
                PatternComplianceEvent.EVALUATION_COMPLETED,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "audited_records": 0,
                    "anomalous_records": 0,
                },
            )
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{self.column}' contains no non-null values; pattern audit skipped.",
                self._build_metrics(
                    audited_records=0,
                    anomalous_records=0,
                    anomaly_ratio=0.0,
                    total_violations=0,
                    violation_counts={},
                ),
            )

        anomaly_ratio = anomalous_records / audited_records
        metrics = self._build_metrics(
            audited_records=audited_records,
            anomalous_records=anomalous_records,
            anomaly_ratio=anomaly_ratio,
            total_violations=total_violations,
            violation_counts=violation_counts,
        )

        if anomaly_ratio <= self.max_anomaly_ratio:
            self.logger.info(
                PatternComplianceEvent.EVALUATION_COMPLETED,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "audited_records": audited_records,
                    "anomalous_records": anomalous_records,
                },
            )
            return (
                CheckStatus.PASSED,
                None,
                f"All records in '{self.column}' conform to configured pattern requirements.",
                metrics,
            )

        self.logger.info(
            PatternComplianceEvent.ANOMALIES_DETECTED,
            extra={
                "check_name": self.name,
                "column": self.column,
                "audited_records": audited_records,
                "anomalous_records": anomalous_records,
                "total_violations": total_violations,
            },
        )
        return (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
            (
                f"Detected pattern anomalies affecting "
                f"{anomalous_records} of {audited_records} record(s) "
                f"in column '{self.column}'."
            ),
            metrics,
        )
