"""In-memory BaselineStore implementation for contract tests."""

from datapulse.core.baseline_store import BaselineConflictError
from datapulse.core.schema_baseline import SchemaBaseline


class InMemoryBaselineStore:
    """Append-only in-memory store keyed by dataset name and version."""

    def __init__(self) -> None:
        self._baselines: dict[tuple[str, int], SchemaBaseline] = {}

    def get_latest(self, dataset_name: str) -> SchemaBaseline | None:
        """Return the highest-version baseline belonging to a dataset."""
        matching = (
            baseline
            for (stored_dataset, _), baseline in self._baselines.items()
            if stored_dataset == dataset_name
        )

        return max(matching, key=lambda baseline: baseline.version, default=None)

    def append(self, baseline: SchemaBaseline) -> None:
        """Append a baseline unless its dataset/version key already exists."""
        key = (baseline.dataset_name, baseline.version)

        if key in self._baselines:
            raise BaselineConflictError(
                f"Baseline already exists for dataset "
                f"{baseline.dataset_name!r} at version {baseline.version}."
            )

        self._baselines[key] = baseline
