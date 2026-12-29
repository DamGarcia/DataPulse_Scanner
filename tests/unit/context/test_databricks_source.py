from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from datapulse.context.sources.databricks_source import (
    DatabricksDatasetSource,
    build_databricks_relation_query,
    get_databricks_session_user,
    pin_delta_snapshot,
)
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.spec.specifications import DatabricksDatasetSpec, DatabricksFilter


class _Cursor:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self.row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self.row


class _Engine:
    def __init__(self, rows: list[tuple[Any, ...] | None]) -> None:
        self.rows = deque(rows)
        self.queries: list[str] = []

    def execute(self, query: str) -> _Cursor:
        self.queries.append(query)
        return _Cursor(self.rows.popleft())


def _spec(**overrides: Any) -> DatabricksDatasetSpec:
    values: dict[str, Any] = {
        "name": "target",
        "catalog": "analytics",
        "schema": "quality",
        "table_name": "results",
    }
    values.update(overrides)
    return DatabricksDatasetSpec(**values)


def test_databricks_dataset_source_registers_relation_view() -> None:
    class _RegisterEngine:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def execute(self, query: str) -> None:
            self.queries.append(query)

    engine = _RegisterEngine()
    source = DatabricksDatasetSource.from_spec(_spec(version=42))

    source.register_view(engine, "target_view")

    assert engine.queries == [
        "CREATE OR REPLACE TEMPORARY VIEW `target_view` AS "
        "SELECT * FROM `analytics`.`quality`.`results` VERSION AS OF 42"
    ]


def test_pin_delta_snapshot_checks_format_and_resolves_latest_version() -> None:
    engine = _Engine([("delta",), (42,)])

    pinned = pin_delta_snapshot(_spec(), engine)

    assert pinned.version == 42
    assert engine.queries == [
        "DESCRIBE DETAIL `analytics`.`quality`.`results`",
        "DESCRIBE HISTORY `analytics`.`quality`.`results` LIMIT 1",
    ]


def test_pin_delta_snapshot_rejects_non_delta_relation() -> None:
    engine = _Engine([("iceberg",)])

    with pytest.raises(CheckConfigurationError, match="only direct Delta"):
        pin_delta_snapshot(_spec(), engine)

    assert len(engine.queries) == 1


def test_pin_delta_snapshot_rejects_missing_version() -> None:
    with pytest.raises(CheckExecutionError, match="invalid latest version"):
        pin_delta_snapshot(_spec(), _Engine([("delta",), None]))


def test_build_relation_query_uses_the_pinned_version() -> None:
    query = build_databricks_relation_query(_spec(version=42))

    assert query == ("SELECT * FROM `analytics`.`quality`.`results` VERSION AS OF 42")


def test_build_relation_query_preserves_case_insensitive_mkv_filter() -> None:
    query = build_databricks_relation_query(
        _spec(
            filters=(
                DatabricksFilter(
                    column="mkv_number",
                    operator="=",
                    value="mkv-1042",
                    case_insensitive=True,
                ),
            )
        )
    )

    assert "LOWER(TRIM(CAST(`mkv_number` AS STRING))) = LOWER('mkv-1042')" in query


def test_build_relation_query_renders_mkv_pattern_filter() -> None:
    query = build_databricks_relation_query(
        _spec(
            filters=(
                DatabricksFilter(
                    column="mkv_number", operator="RLIKE", value=r"^mkv\d+$"
                ),
            )
        )
    )

    assert r"LOWER(TRIM(CAST(`mkv_number` AS STRING))) RLIKE '^mkv\\d+$'" in query


def test_databricks_session_user_fails_closed_when_missing() -> None:
    assert get_databricks_session_user(_Engine([("user@example.com",)])) == (
        "user@example.com"
    )
    with pytest.raises(CheckExecutionError, match="no authenticated principal"):
        get_databricks_session_user(_Engine([(None,)]))
