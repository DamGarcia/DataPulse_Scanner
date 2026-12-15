"""Shared fixtures for schema baseline domain and persistence tests.

Provides:
    - A reusable SchemaBaseline factory with configurable dataset names and versions.
    - Consistent baseline metadata, origin, and representative column schemas.
    - UTC-aware creation timestamps and a standard test creator identity.
    - A factory that returns fresh InMemoryBaselineStore instances.
    - BaselineStore protocol-compatible fixtures for isolated persistence contract tests.
"""

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from datapulse.core.baseline_store import BaselineStore
from datapulse.core.schema_baseline import (
    BaselineOrigin,
    ColumnSchema,
    SchemaBaseline,
)
from tests.unit.core.schema_baseline.in_memory_baseline_store import (
    InMemoryBaselineStore,
)


@pytest.fixture
def baseline_factory() -> Callable[[str, int], SchemaBaseline]:
    """Create valid baselines with a supplied dataset name and version."""

    def factory(dataset_name: str, version: int) -> SchemaBaseline:
        return SchemaBaseline(
            dataset_name=dataset_name,
            environment="DEV",
            catalog="LOCAL",
            version=version,
            origin=BaselineOrigin.AUTO_FIRST_RUN,
            columns=(
                ColumnSchema(name="customer_id", dtype="BIGINT"),
                ColumnSchema(name="email", dtype="VARCHAR"),
            ),
            created_at=datetime.now(UTC),
            created_by="pytest",
        )

    return factory


@pytest.fixture
def baseline_store_factory() -> Callable[[], BaselineStore]:
    """Provide a fresh in-memory store for each contract test."""
    return InMemoryBaselineStore
