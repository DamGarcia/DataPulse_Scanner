from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from datapulse.context.sources.csv_source import CsvDatasetSource
from datapulse.core.sql_utils import mkv_number_pattern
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


@pytest.mark.parametrize(
    "user_input,expected",
    [
        ("mk2001", ["MK-2001", "MKV-2001", " mkv 2001 ", "MKV2001"]),
        ("v2001", ["V2001"]),
        ("mk/v-2001", ["MK-2001", "MKV-2001", " mkv 2001 ", "MKV2001", "V2001"]),
    ],
)
def test_mkv_pattern_matches_dataset_spellings(
    tmp_path: Path, user_input: str, expected: list[str]
) -> None:
    csv_path = tmp_path / "records.csv"
    csv_path.write_text(
        "mkv_number\nMK-2001\nMKV-2001\n mkv 2001 \nMKV2001\nMKV-20010\nMKV-12001\nV2001\n"
        "MK_2001\nV_2001\n",
        encoding="utf-8",
    )
    spec = CsvDatasetSpec(
        name="records",
        path=csv_path,
        header=True,
        filters=(
            CsvFilter(
                column="mkv_number",
                operator="RLIKE",
                value=mkv_number_pattern(user_input),
            ),
        ),
    )
    connection = duckdb.connect(":memory:")
    try:
        CsvDatasetSource.from_spec(spec).register_view(connection, "records_view")
        rows = connection.execute("SELECT mkv_number FROM records_view").fetchall()
    finally:
        connection.close()

    assert [row[0] for row in rows] == expected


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
