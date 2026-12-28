from __future__ import annotations

from pathlib import Path
from typing import Any

from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
from datapulse.coordinator.runner_coordinator import SuiteRunCoordinator
from datapulse.core.check_result import Run
from datapulse.core.common import CheckStatus
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.spec.specifications import (
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    RowCountCheckSpec,
    SuiteSpec,
)

_REPO_ROOT = Path(__file__).parents[3]


class _MemoryLedger:
    def __init__(self) -> None:
        self.runs: list[Run] = []
        self.baselines: list[SchemaBaseline] = []

    def latest_baseline(
        self,
        _dataset_name: str,
        *,
        environment: str,
        catalog: str,
    ) -> SchemaBaseline | None:
        del environment, catalog
        return None

    def record_validation_run(
        self,
        validation_run: Run,
        *,
        new_baseline: SchemaBaseline | None = None,
        **_kwargs: Any,
    ) -> None:
        self.runs.append(validation_run)
        if new_baseline is not None:
            self.baselines.append(new_baseline)


def test_full_supplied_csv_pair_passes_local_smoke_scan() -> None:
    ledger = _MemoryLedger()
    suite = SuiteSpec(
        name="sample_csv_smoke",
        dataset=CsvDatasetSpec(
            name="stability_results",
            path=_REPO_ROOT / "stability_data.csv",
            header=True,
        ),
        checks=(
            RowCountCheckSpec(
                type="row_count",
                name="row_count",
                min_rows=240,
                max_rows=240,
            ),
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="cross_table_comparison",
                baseline_table="stability_result",
                dedup_key_fields=("mkv_number", "test_id"),
                metadata_fields=("source_system_name",),
                compare_columns=("value_numeric",),
                target_environment="DEV",
            ),
        ),
    )
    engine = CheckExecutionEngine(
        audit_ledger=ledger,
        environment="DEV",
        catalog="LOCAL",
        baseline_csv_spec=CsvDatasetSpec(
            name="stability_result",
            path=_REPO_ROOT / "stability_result.csv",
            header=True,
        ),
    )

    outcome = SuiteRunCoordinator(
        engine=engine,
        audit_ledger=ledger,
    ).execute_and_persist(suite)

    assert outcome.run.overall_status is CheckStatus.PASSED
    assert outcome.run.results[0].metrics["row_count"] == 240
    assert len(ledger.runs) == 1
    assert len(ledger.baselines) == 1
