"""
Validates a runtime dataset schema against an approved SchemaBaseline and
detects structural regressions before downstream consumers are impacted.

Architectural Role:
- Quality gate evaluator within the DataPulse validation framework.
- Executes metadata-based schema validation against a runtime dataset
  adhering to the canonical BaseCheck lifecycle contract.
"""

from __future__ import annotations

from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.events import SchemaRegressionEvent
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import normalize_dtype
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, SchemaRegressionCheckSpec


class SchemaRegressionCheck(BaseCheck):
    """
    Evaluates schema compatibility between a runtime dataset and an approved
    SchemaBaseline under the canonical BaseCheck execution contract.

    Responsibilities:
    - Stage 1 (pre_check): Validate dataset identifier structure for the active dialect.
    - Stage 2 (run_check): Retrieve schema metadata via execution context and detect drift.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        schema_baseline: SchemaBaseline,  # Approved schema definition used as comparison source
        allow_added_columns: bool = True,  # When True, newly introduced columns are reported but do not fail validation
        severity: Severity = Severity.CRITICAL,  # Business impact classification for failures
        name: str = "schema_regression_audit",  # Human-readable identifier for reporting
    ) -> None:
        super().__init__(name=name, severity=severity)
        if schema_baseline is None:
            raise ValueError(
                f"{self.__class__.__name__} requires a non-None 'schema_baseline'."
            )
        self.schema_baseline = schema_baseline
        self.allow_added_columns = allow_added_columns

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, SchemaRegressionCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects SchemaRegressionCheckSpec, got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(
            runtime_deps,
            allowed_keys=frozenset({"schema_baseline"}),
        )
        baseline = runtime_deps.get("schema_baseline")
        if baseline is None:
            raise ValueError(
                f"{cls.__name__} requires 'schema_baseline' in runtime_deps."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            schema_baseline=baseline,
            allow_added_columns=spec.allow_added_columns,
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """
        Stage 1: Validate dataset identifier structure for the active dialect.

        - `duckdb`: requires a single view/table identifier (`name`).
        - `databricks`: requires a 3-part Unity Catalog identifier (`catalog.schema.table`).

        Raises:
            CheckConfigurationError: If the runtime dataset identifier is malformed
                or does not match the expected segment count for `context.dialect`.
        """
        identifier = context.virtual_table_identifier
        try:
            if not isinstance(identifier, str) or not identifier.strip():
                raise CheckConfigurationError(
                    "Dataset relation identifier cannot be empty."
                )

            parts = identifier.split(".")
            if context.dialect == "databricks":
                if len(parts) != 3:
                    raise CheckConfigurationError(
                        "Databricks dialect requires a 3-part 'catalog.schema.table' "
                        f"identifier, got {identifier!r}."
                    )
            elif len(parts) != 1:
                raise CheckConfigurationError(
                    f"DuckDB dialect requires a single view/table identifier, got {identifier!r}."
                )

            context.format_relation(identifier)
        except CheckConfigurationError:
            self.logger.warning(
                "Invalid dataset relation configuration for schema regression check.",
                extra={
                    "event": SchemaRegressionEvent.CONFIGURATION_INVALID,
                    "dialect": context.dialect,
                },
            )
            raise

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Execute core schema regression validation against the runtime dataset.

        Returns:
            Tuple containing CheckStatus, ReasonCode (or None), message, and metrics payload.
        """
        view_name = context.virtual_table_identifier
        self.logger.info(
            "Starting schema regression validation.",
            extra={
                "event": SchemaRegressionEvent.EVALUATION_STARTED,
                "dataset": view_name,
                "baseline_version": self.schema_baseline.version,
                "dialect": context.dialect,
            },
        )

        runtime_columns = self._load_runtime_columns(context)

        baseline_columns = {
            self._normalize_column_name(column.name): normalize_dtype(column.dtype)
            for column in self.schema_baseline.columns
        }

        missing_columns, type_mismatches, added_columns = self._diff_schemas(
            baseline_columns=baseline_columns,
            runtime_columns=runtime_columns,
        )

        is_failed = bool(
            missing_columns
            or type_mismatches
            or (not self.allow_added_columns and added_columns)
        )

        metrics: dict[str, Any] = {
            "baseline_version": self.schema_baseline.version,
            "missing_columns": missing_columns,
            "type_mismatches": type_mismatches,
            "added_columns": added_columns,
            "missing_column_count": len(missing_columns),
            "type_mismatch_count": len(type_mismatches),
            "added_column_count": len(added_columns),
        }

        if is_failed:
            self.logger.warning(
                "Schema drift detected during regression validation.",
                extra={
                    "event": SchemaRegressionEvent.SCHEMA_DRIFT_DETECTED,
                    "dataset": view_name,
                    "baseline_version": self.schema_baseline.version,
                    "missing_column_count": len(missing_columns),
                    "type_mismatch_count": len(type_mismatches),
                    "added_column_count": len(added_columns),
                },
            )

        status = CheckStatus.FAILED if is_failed else CheckStatus.PASSED
        self.logger.info(
            "Schema regression validation completed.",
            extra={
                "event": SchemaRegressionEvent.EVALUATION_COMPLETED,
                "dataset": view_name,
                "baseline_version": self.schema_baseline.version,
                "missing_column_count": len(missing_columns),
                "type_mismatch_count": len(type_mismatches),
                "added_column_count": len(added_columns),
                "allow_added_columns": self.allow_added_columns,
                "status": status.value,
            },
        )

        if not is_failed:
            return (
                CheckStatus.PASSED,
                None,
                f"Dataset schema matches baseline version {self.schema_baseline.version}.",
                metrics,
            )

        reason = (
            ReasonCode.COLUMN_MISSING if missing_columns else ReasonCode.SCHEMA_CHANGED
        )

        return (
            CheckStatus.FAILED,
            reason,
            (
                "Schema drift detected: "
                f"{len(missing_columns)} missing column(s), "
                f"{len(type_mismatches)} type mismatch(es), "
                f"{len(added_columns)} added column(s)."
            ),
            metrics,
        )

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        """Stage 3: Post-check enrichment hook."""
        return result

    def _load_runtime_columns(
        self,
        context: QualityGateExecutionContext,
    ) -> dict[str, str]:
        """Retrieve and normalize {column_name: canonical_dtype} mappings via context."""
        try:
            raw_column_types = context.get_column_types()
        except Exception:
            self.logger.error(
                "Failed to retrieve runtime schema metadata.",
                extra={
                    "event": SchemaRegressionEvent.QUERY_FAILED,
                    "dataset": context.virtual_table_identifier,
                    "dialect": context.dialect,
                },
            )
            raise

        runtime_columns: dict[str, str] = {}
        for raw_name, raw_dtype in raw_column_types.items():
            col_name = self._normalize_column_name(raw_name)
            if col_name in runtime_columns:
                self.logger.error(
                    "Duplicate column name detected in runtime schema.",
                    extra={
                        "event": SchemaRegressionEvent.DUPLICATE_COLUMN_DETECTED,
                        "dataset": context.virtual_table_identifier,
                        "column": col_name,
                    },
                )
                raise ValueError(
                    f"Duplicate column name detected in runtime schema: {col_name!r}"
                )
            runtime_columns[col_name] = normalize_dtype(raw_dtype)

        return runtime_columns

    @staticmethod
    def _diff_schemas(
        *,
        baseline_columns: dict[str, str],
        runtime_columns: dict[str, str],
    ) -> tuple[list[str], dict[str, dict[str, str]], list[str]]:
        """Compute missing columns, type mismatches, and added columns."""
        missing_columns = [
            col for col in baseline_columns if col not in runtime_columns
        ]
        type_mismatches = {
            col: {
                "expected": baseline_columns[col],
                "observed": runtime_columns[col],
            }
            for col in baseline_columns
            if col in runtime_columns and baseline_columns[col] != runtime_columns[col]
        }
        added_columns = [col for col in runtime_columns if col not in baseline_columns]
        return missing_columns, type_mismatches, added_columns

    @staticmethod
    def _normalize_column_name(name: str) -> str:
        """Normalize column identifiers to avoid case-sensitivity false positives."""
        return str(name).lower()
