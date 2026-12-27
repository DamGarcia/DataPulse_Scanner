"""Unit tests for schema baseline domain models and validation contracts.

Verifies:
    - BaselineOrigin enum values and origin classifications.
    - Valid ColumnSchema construction and default statistics initialization.
    - Acceptance of column statistics and rejection of missing required fields.
    - Rejection of extra fields and enforcement of immutable column attributes.
    - Valid SchemaBaseline construction and supported baseline origins.
    - Optional source run identifier acceptance.
    - Positive version and non-empty column collection requirements.
    - Duplicate column-name detection.
    - Non-empty created_by validation and extra-field rejection.
    - Enforcement of immutable schema baseline attributes.
    - Valid DriftEvent construction and field preservation.
    - Positive baseline version requirements for drift events.
    - Rejection of extra drift event fields and enforcement of immutability.
"""

from collections.abc import Callable
from uuid import uuid4

import pytest
from pydantic import ValidationError

from datapulse.core.schema_baseline import (
    BaselineOrigin,
    ColumnSchema,
    DriftEvent,
    SchemaBaseline,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


class TestBaselineOrigin:
    def test_declares_expected_origins(self) -> None:
        assert BaselineOrigin.AUTO_FIRST_RUN.value == "AUTO_FIRST_RUN"
        assert BaselineOrigin.EXPLICIT_UPDATE.value == "EXPLICIT_UPDATE"


class TestColumnSchema:
    def test_constructs_valid_column(self) -> None:
        column = ColumnSchema(name="customer_id", dtype="BIGINT")

        assert column.name == "customer_id"
        assert column.dtype == "BIGINT"
        assert column.stats == {}

    def test_accepts_statistics(self) -> None:
        column = ColumnSchema(
            name="amount",
            dtype="DOUBLE",
            stats={"mean": 12.5, "null_rate": 0.0},
        )

        assert column.stats == {"mean": 12.5, "null_rate": 0.0}

    def test_rejects_missing_required_fields(self) -> None:
        with pytest.raises(ValidationError):
            ColumnSchema.model_validate({"name": "customer_id"})

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            ColumnSchema.model_validate(
                {
                    "name": "customer_id",
                    "dtype": "BIGINT",
                    "unexpected": True,
                }
            )

    def test_model_fields_are_frozen(self) -> None:
        column = ColumnSchema(name="customer_id", dtype="BIGINT")

        with pytest.raises(ValidationError):
            column.dtype = "VARCHAR"  # type: ignore[misc]


class TestSchemaBaseline:
    def test_constructs_valid_baseline(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)

        assert baseline.dataset_name == "customers"
        assert baseline.version == 1
        assert baseline.origin is BaselineOrigin.AUTO_FIRST_RUN
        assert len(baseline.columns) == 2

    def test_accepts_explicit_update_origin(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["origin"] = BaselineOrigin.EXPLICIT_UPDATE

        updated = SchemaBaseline.model_validate(data)

        assert updated.origin is BaselineOrigin.EXPLICIT_UPDATE

    def test_accepts_source_run_id(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        run_id = uuid4()
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["source_run_id"] = run_id

        updated = SchemaBaseline.model_validate(data)

        assert updated.source_run_id == run_id

    @pytest.mark.parametrize("version", [0, -1])
    def test_rejects_non_positive_version(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
        version: int,
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["version"] = version

        with pytest.raises(ValidationError):
            SchemaBaseline.model_validate(data)

    def test_rejects_empty_columns(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["columns"] = ()

        with pytest.raises(ValidationError):
            SchemaBaseline.model_validate(data)

    def test_rejects_duplicate_column_names(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["columns"] = (
            ColumnSchema(name="customer_id", dtype="BIGINT"),
            ColumnSchema(name="customer_id", dtype="VARCHAR"),
        )

        with pytest.raises(ValidationError, match="duplicate column names"):
            SchemaBaseline.model_validate(data)

    def test_rejects_empty_created_by(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["created_by"] = ""

        with pytest.raises(ValidationError):
            SchemaBaseline.model_validate(data)

    def test_rejects_extra_fields(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)
        data = baseline.model_dump()
        data["unexpected"] = True

        with pytest.raises(ValidationError):
            SchemaBaseline.model_validate(data)

    def test_model_fields_are_frozen(
        self,
        baseline_factory: Callable[[str, int], SchemaBaseline],
    ) -> None:
        baseline = baseline_factory("customers", 1)

        with pytest.raises(ValidationError):
            baseline.version = 2  # type: ignore[misc]


class TestDriftEvent:
    def test_constructs_valid_drift_event(self) -> None:
        run_id = uuid4()

        event = DriftEvent(
            run_id=run_id,
            check_name="row_count_drift",
            column_name="customer_id",
            metric="null_rate",
            observed=0.15,
            threshold=0.05,
            baseline_version=1,
        )

        assert event.run_id == run_id
        assert event.metric == "null_rate"
        assert event.baseline_version == 1

    @pytest.mark.parametrize("version", [0, -1])
    def test_rejects_non_positive_baseline_version(
        self,
        version: int,
    ) -> None:
        with pytest.raises(ValidationError):
            DriftEvent(
                run_id=uuid4(),
                check_name="row_count_drift",
                column_name="customer_id",
                metric="null_rate",
                observed=0.15,
                threshold=0.05,
                baseline_version=version,
            )

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            DriftEvent.model_validate(
                {
                    "run_id": uuid4(),
                    "check_name": "row_count_drift",
                    "column_name": "customer_id",
                    "metric": "null_rate",
                    "observed": 0.15,
                    "threshold": 0.05,
                    "baseline_version": 1,
                    "unexpected": True,
                }
            )

    def test_model_fields_are_frozen(self) -> None:
        event = DriftEvent(
            run_id=uuid4(),
            check_name="row_count_drift",
            column_name="customer_id",
            metric="null_rate",
            observed=0.15,
            threshold=0.05,
            baseline_version=1,
        )

        with pytest.raises(ValidationError):
            event.baseline_version = 2  # type: ignore[misc]
