"""Behavioral contract tests for baseline storage and version management.

Verifies:
    - Empty-store and unknown-dataset retrieval behavior.
    - Retrieval of appended baselines and highest-version selection.
    - Latest-version selection independent of append order.
    - Dataset isolation during baseline retrieval.
    - Successful append operations and return-value contracts.
    - Support for multiple versions of the same dataset.
    - Support for identical version numbers across different datasets.
    - Duplicate dataset-version conflict detection.
    - Preservation of existing baselines after rejected duplicate appends.
    - Conflict isolation by dataset name and version combination.
"""

from collections.abc import Callable

import pytest

from datapulse.core.baseline_store import BaselineConflictError, BaselineStore
from datapulse.core.schema_baseline import SchemaBaseline

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


@pytest.fixture
def store(
    baseline_store_factory: Callable[[], BaselineStore],
) -> BaselineStore:
    """Provide a fresh store for each test."""
    return baseline_store_factory()


class TestBaselineStoreGetLatest:
    def test_returns_none_when_dataset_has_no_baselines(
        self,
        store: BaselineStore,
    ) -> None:
        assert store.get_latest("customers") is None

    def test_returns_appended_baseline(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        store.append(baseline)

        assert store.get_latest("customers") == baseline

    def test_returns_highest_version(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baselines = [
            baseline_factory("customers", 1),
            baseline_factory("customers", 3),
            baseline_factory("customers", 2),
        ]

        for baseline in baselines:
            store.append(baseline)

        assert store.get_latest("customers") == baselines[1]

    def test_highest_version_is_independent_of_append_order(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baselines = [
            baseline_factory("customers", 3),
            baseline_factory("customers", 1),
            baseline_factory("customers", 2),
        ]

        for baseline in baselines:
            store.append(baseline)

        assert store.get_latest("customers") == baselines[0]

    def test_latest_version_is_scoped_to_dataset(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        customer_baseline = baseline_factory("customers", 2)
        order_baseline = baseline_factory("orders", 5)

        store.append(customer_baseline)
        store.append(order_baseline)

        assert store.get_latest("customers") == customer_baseline
        assert store.get_latest("orders") == order_baseline

    def test_returns_none_for_unknown_dataset(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        store.append(baseline_factory("customers", 1))

        assert store.get_latest("unknown_dataset") is None


class TestBaselineStoreAppend:
    def test_append_returns_none(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        result = store.append(baseline_factory("customers", 1))

        assert result is None

    def test_allows_multiple_versions_for_same_dataset(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        first = baseline_factory("customers", 1)
        second = baseline_factory("customers", 2)

        store.append(first)
        store.append(second)

        assert store.get_latest("customers") == second

    def test_allows_same_version_for_different_datasets(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        customers = baseline_factory("customers", 1)
        orders = baseline_factory("orders", 1)

        store.append(customers)
        store.append(orders)

        assert store.get_latest("customers") == customers
        assert store.get_latest("orders") == orders

    def test_duplicate_dataset_version_raises_conflict(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        first = baseline_factory("customers", 1)
        duplicate = baseline_factory("customers", 1)

        store.append(first)

        with pytest.raises(BaselineConflictError):
            store.append(duplicate)

    def test_duplicate_does_not_replace_existing_baseline(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        original = baseline_factory("customers", 1)
        duplicate = baseline_factory("customers", 1)

        store.append(original)

        with pytest.raises(BaselineConflictError):
            store.append(duplicate)

        assert store.get_latest("customers") == original

    def test_conflict_is_scoped_to_dataset_and_version(
        self,
        store: BaselineStore,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        customer_v1 = baseline_factory("customers", 1)
        customer_v2 = baseline_factory("customers", 2)
        order_v1 = baseline_factory("orders", 1)

        store.append(customer_v1)
        store.append(customer_v2)
        store.append(order_v1)

        assert store.get_latest("customers") == customer_v2
        assert store.get_latest("orders") == order_v1
