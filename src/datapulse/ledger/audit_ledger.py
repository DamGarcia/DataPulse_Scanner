"""Canonical audit-ledger contract for PostgreSQL implementations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from datapulse.core.check_result import Run
from datapulse.core.schema_baseline import DriftEvent, SchemaBaseline


class BaselineConflictError(RuntimeError):
    """Another writer advanced this dataset's baseline history before this write landed."""


class AuditLedgerRepository(Protocol):
    """Persistence boundary required by execution and coordinator components."""

    def latest_baseline(
        self,
        dataset_name: str,
        *,
        environment: str,
        catalog: str,
        source_relation: str | None = None,
    ) -> SchemaBaseline | None:
        """Return the latest baseline for a dataset."""
        ...

    def record_validation_run(
        self,
        validation_run: Run,
        *,
        new_baseline: SchemaBaseline | None = None,
        drift_events: Sequence[DriftEvent] = (),
    ) -> None:
        """Persist a validation run atomically."""
        ...
