from pathlib import Path
import pandas as pd
import pytest
from datapulse.engine.loader import (
    CsvDatasetLoader,
    CsvDatasetSpec,
    DatasetNotFoundError,
    DatasetSchemaError,
    load_dataset,
)


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    csv_file = tmp_path / "orders.csv"
    csv_file.write_text(
        "order_id,customer_code,amount\n101,CUST_A,99.50\n102,CUST_B,150.00\n103,CUST_C,20.00\n",
        encoding="utf-8",
    )
    return csv_file


def test_csv_loader_reads_valid_dataset(sample_csv: Path) -> None:
    spec = CsvDatasetSpec(name="valid_orders", path=sample_csv)
    df = load_dataset(spec)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == ["order_id", "customer_code", "amount"]


def test_csv_loader_applies_sample_limit(sample_csv: Path) -> None:
    spec = CsvDatasetSpec(name="sampled_orders", path=sample_csv, sample_size=2)
    df = load_dataset(spec)

    assert len(df) == 2


def test_csv_loader_applies_column_projection(sample_csv: Path) -> None:
    spec = CsvDatasetSpec(
        name="projected_orders",
        path=sample_csv,
        columns=["order_id", "amount"],
    )
    df = load_dataset(spec)

    assert list(df.columns) == ["order_id", "amount"]


def test_csv_loader_raises_schema_error_on_missing_column(sample_csv: Path) -> None:
    spec = CsvDatasetSpec(
        name="invalid_schema",
        path=sample_csv,
        columns=["non_existent_column"],
    )
    with pytest.raises(DatasetSchemaError):
        load_dataset(spec)


def test_csv_loader_raises_not_found(tmp_path: Path) -> None:
    spec = CsvDatasetSpec(
        name="missing_dataset",
        path=tmp_path / "does_not_exist.csv",
    )
    with pytest.raises(DatasetNotFoundError):
        load_dataset(spec)
