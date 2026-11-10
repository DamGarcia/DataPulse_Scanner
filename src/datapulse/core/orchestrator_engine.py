"""DataPulse Execution Engine: Orchestrates checks against DuckDB and Pandas."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import duckdb

from datapulse.core.models.results import CheckResult, Run
from datapulse.core.services.config.specifications import (
    CheckSpec,
    ClusterDetectionCheckSpec,
    DataPatternAnomalyCheckSpec,
    LevenshteinMatchCheckSpec,
    PluginCheckSpec,
    SuiteSpec,
)
from datapulse.engine.check_registry import CheckRegistry
from datapulse.engine.runtime_execution_context import QualityGateExecutionContext

if TYPE_CHECKING:
    import pandas as pd

# Plugin params are splatted next to these keywords. A collision would raise an
# opaque "multiple values for keyword argument" TypeError, so we reject it up front.
_RESERVED_PLUGIN_KWARGS: frozenset[str] = frozenset({"df", "severity"})


class ExecutionEngine:
    """Core orchestration engine dispatching checks across the execution lifecycle."""

    def __init__(self, registry: CheckRegistry | None = None) -> None:
        self.registry: CheckRegistry = registry or CheckRegistry()

    @staticmethod
    def _calculate_spec_hash(suite: SuiteSpec) -> str:
        """Compute deterministic SHA256 signature of the executed SuiteSpec."""
        spec_dict: dict[str, Any] = suite.model_dump(mode="json")
        encoded_spec: bytes = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded_spec).hexdigest()

    def _dispatch_check(self, check_spec: CheckSpec, df: pd.DataFrame) -> CheckResult:
        """Route one check spec to its handler using its concrete spec class."""
        handler = self.registry.resolve(check_spec.type)

        # isinstance (not `type == "..."`) so Mypy narrows the union per branch.
        if isinstance(check_spec, DataPatternAnomalyCheckSpec):
            return handler(
                df=df,
                column=check_spec.column,
                severity=check_spec.severity,
                pattern=check_spec.pattern,
                max_anomaly_ratio=check_spec.max_anomaly_ratio,
            )
        if isinstance(check_spec, LevenshteinMatchCheckSpec):
            return handler(
                df=df,
                column=check_spec.column,
                severity=check_spec.severity,
                max_distance=check_spec.max_distance,
            )
        if isinstance(check_spec, ClusterDetectionCheckSpec):
            # Known limitation: only the first column is evaluated; the spec allows several.
            return handler(
                df=df,
                column=check_spec.columns[0],
                severity=check_spec.severity,
                min_cluster_similarity=check_spec.min_similarity_ratio,
            )
        if isinstance(check_spec, PluginCheckSpec):
            collisions = _RESERVED_PLUGIN_KWARGS & check_spec.params.keys()
            if collisions:
                raise ValueError(
                    f"plugin check {check_spec.name!r} params use reserved keys: "
                    f"{sorted(collisions)}"
                )
            return handler(df=df, severity=check_spec.severity, **check_spec.params)

        # Fail loudly instead of the old getattr(..., df.columns[0]) fallback, which
        # silently evaluated the wrong column for specs that expose `columns`.
        raise NotImplementedError(
            f"no dispatch wired for check type {check_spec.type!r}"
        )

    def execute_suite(self, suite: SuiteSpec, df: pd.DataFrame) -> Run:
        """Execute all configured checks in a suite and aggregate results into a Run."""
        started_at: datetime = datetime.now(UTC)
        connection: duckdb.DuckDBPyConnection = duckdb.connect(database=":memory:")
        view_name: str = f"view_{suite.dataset.name}"

        try:
            connection.register(view_name, df)
            context = QualityGateExecutionContext(
                duckdb_connection=connection,
                virtual_table_identifier=view_name,
                suite_specification=suite,
                dataset_identifier=suite.dataset.name,
                tabular_dataframe=df,
            )
            frame = context.get_in_memory_dataframe()
            results: list[CheckResult] = [
                self._dispatch_check(spec, frame) for spec in suite.checks
            ]
        finally:
            # A raising handler must not leak the connection.
            connection.close()

        return Run.from_results(
            suite_name=suite.name,
            dataset_name=suite.dataset.name,
            spec_sha256=self._calculate_spec_hash(suite),
            started_at=started_at,
            finished_at=datetime.now(UTC),
            results=results,
        )
