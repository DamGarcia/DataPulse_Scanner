"""DataPulse Execution Engine: Orchestrates BaseCheck lifecycles against DuckDB and Pandas."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import duckdb

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.specifications import CheckSpec, PluginCheckSpec, SuiteSpec

if TYPE_CHECKING:
    import pandas as pd

    from datapulse.core.schema_baseline import SchemaBaseline


class ExecutionEngine:
    """Core orchestration engine dispatching BaseCheck evaluators across their lifecycle."""

    def __init__(
        self,
        registry: CheckRegistry | None = None,
        schema_baseline: SchemaBaseline | None = None,
    ) -> None:
        self.registry: CheckRegistry = registry or CheckRegistry()
        self.schema_baseline: SchemaBaseline | None = schema_baseline

    @staticmethod
    def _calculate_spec_hash(suite: SuiteSpec) -> str:
        """Compute deterministic SHA-256 signature of the executed SuiteSpec."""
        spec_dict: dict[str, Any] = suite.model_dump(mode="json")
        encoded_spec: bytes = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded_spec).hexdigest()

    def _evaluate_spec(
        self,
        check_spec: CheckSpec,
        context: QualityGateExecutionContext,
    ) -> CheckResult:
        """Resolve, instantiate via `from_spec`, and execute one check lifecycle."""
        try:
            check_cls = self.registry.resolve(check_spec.type)
        except KeyError as exc:
            return CheckResult(
                check_name=check_spec.name,
                check_type=check_spec.type,
                severity=check_spec.severity,
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.UNKNOWN_CHECK_TYPE,
                message=f"No check evaluator registered for type {check_spec.type!r}: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=0,
            )

        try:
            if not isinstance(check_cls, type) or not issubclass(check_cls, BaseCheck):
                raise TypeError(
                    f"Registered handler for {check_spec.type!r} must be a BaseCheck subclass, "
                    f"got {check_cls!r}."
                )

            # Delegate all spec unpacking and validation directly to the concrete check class
            evaluator = check_cls.from_spec(
                check_spec,
                schema_baseline=self.schema_baseline,
            )
        except Exception as exc:
            reason = (
                ReasonCode.PLUGIN_LOAD_FAILED
                if isinstance(check_spec, PluginCheckSpec)
                else ReasonCode.ENGINE_ERROR
            )
            return CheckResult(
                check_name=check_spec.name,
                check_type=check_spec.type,
                severity=check_spec.severity,
                status=CheckStatus.ERROR,
                reason_code=reason,
                message=f"Failed to instantiate check {check_spec.name!r}: {exc}",
                metrics={"exception_type": type(exc).__name__},
                duration_ms=0,
            )

        return evaluator.evaluate(context)

    def execute_suite(self, suite: SuiteSpec, df: pd.DataFrame) -> Run:
        """Execute all configured checks in a suite and aggregate results into a Run."""
        started_at: datetime = datetime.now(UTC)
        connection: duckdb.DuckDBPyConnection = duckdb.connect(database=":memory:")
        view_name: str = f"view_{suite.dataset.name}"

        try:
            connection.register(view_name, df)
            context = QualityGateExecutionContext.initialize_context(
                connection=connection,
                view_name=view_name,
                spec=suite,
                target_path=suite.dataset.name,
                dataframe=df,
            )
            results: list[CheckResult] = [
                self._evaluate_spec(spec, context) for spec in suite.checks
            ]
        finally:
            connection.close()

        return Run.from_results(
            suite_name=suite.name,
            dataset_name=suite.dataset.name,
            spec_sha256=self._calculate_spec_hash(suite),
            started_at=started_at,
            finished_at=datetime.now(UTC),
            results=results,
        )
