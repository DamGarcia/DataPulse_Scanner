from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from datapulse.context.sources.csv_source import CsvDatasetSource
from datapulse.spec.specifications import CsvDatasetSpec, CsvFilter


def test_csv_source_applies_case_insensitive_and_membership_filters(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "records.csv"
    csv_path.write_text(
        "request_id,mkv_number,source_system_name\n"
        "1001,MKV-1042,CRM\n"
        "1002,MKV-1042,CRM\n"
        "2001,MKV-2042,CRM\n",
        encoding="utf-8",
    )
    spec = CsvDatasetSpec(
        name="records",
        path=csv_path,
        header=True,
        filters=(
            CsvFilter(
                column="mkv_number",
                value="mkv-1042",
                case_insensitive=True,
            ),
            CsvFilter(column="request_id", operator="IN", value=(1001,)),
        ),
    )
    connection = duckdb.connect(":memory:")
    try:
        CsvDatasetSource.from_spec(spec).register_view(connection, "records_view")
        rows = connection.execute(
            "SELECT request_id, mkv_number FROM records_view"
        ).fetchall()
    finally:
        connection.close()

    assert rows == [(1001, "MKV-1042")]


def test_csv_source_escapes_string_literals(tmp_path: Path) -> None:
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("name\nO'Reilly\nOther\n", encoding="utf-8")
    spec = CsvDatasetSpec(
        name="records",
        path=csv_path,
        header=True,
        filters=(CsvFilter(column="name", value="O'Reilly"),),
    )
    connection = duckdb.connect(":memory:")
    try:
        CsvDatasetSource.from_spec(spec).register_view(connection, "records_view")
        rows = connection.execute("SELECT name FROM records_view").fetchall()
    finally:
        connection.close()

    assert rows == [("O'Reilly",)]


@pytest.mark.parametrize(
    "values,operator,case_insensitive",
    [
        ((), "IN", False),
        ((1, 2), "=", False),
        ((1, 2), "IN", True),
        (123, "=", True),
    ],
)
def test_csv_filter_rejects_invalid_combinations(
    values: object,
    operator: str,
    case_insensitive: bool,
) -> None:
    with pytest.raises(ValueError):
        CsvFilter(
            column="request_id",
            operator=operator,
            value=values,
            case_insensitive=case_insensitive,
        )
