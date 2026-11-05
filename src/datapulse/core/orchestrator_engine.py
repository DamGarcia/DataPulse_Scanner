"""DataPulse Execution Engine: Orchestrates checks against DuckDB and Pandas."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import duckdb
import pandas as pd
from datapulse.core.services.config.specifications import SuiteSpec
from datapulse.engine.runtime_execution_context import QualityGateExecutionContext
from datapulse.engine.check_registry import CheckRegistry

from src.datapulse.core.models.results import CheckResult, Run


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

    def execute_suite(self, suite: SuiteSpec, df: pd.DataFrame) -> Run:
        """Execute all configured checks in a suite and aggregate results into a Run."""
        started_at: datetime = datetime.now(UTC)
        connection: duckdb.DuckDBPyConnection = duckdb.connect(database=":memory:")
        view_name: str = f"view_{suite.dataset.name}"

        # Register DataFrame into out-of-core DuckDB engine
        connection.register(view_name, df)

        QualityGateExecutionContext(
            connection=connection,
            view_name=view_name,
            suite=suite,
            dataset_name=suite.dataset.name,
            dataframe=df,
        )

        results: list[CheckResult] = []
        for check_spec in suite.checks:
            handler = self.registry.resolve(check_spec.type)

            # Route execution based on check signature requirements
            if check_spec.type == "data_pattern_anomaly":
                result: CheckResult = handler(
                    df=df,
                    column=check_spec.column,
                    severity=check_spec.severity,
                    pattern=check_spec.pattern,
                    max_anomaly_ratio=check_spec.max_anomaly_ratio,
                )
            elif check_spec.type == "levenshtein_match":
                result = handler(
                    df=df,
                    column=check_spec.column,
                    severity=check_spec.severity,
                    max_distance=check_spec.max_distance,
                )
            elif check_spec.type == "cluster_detection":
                result = handler(
                    df=df,
                    column=check_spec.columns[0],
                    severity=check_spec.severity,
                    min_cluster_similarity=check_spec.min_similarity_ratio,
                )
            else:
                # Default dispatch
                result = handler(
                    df=df, column=getattr(check_spec, "column", df.columns[0])
                )

            results.append(result)

        connection.close()
        finished_at: datetime = datetime.now(UTC)

        return Run.from_results(
            suite_name=suite.name,
            dataset_name=suite.dataset.name,
            spec_sha256=self._calculate_spec_hash(suite),
            started_at=started_at,
            finished_at=finished_at,
            results=results,
        )
