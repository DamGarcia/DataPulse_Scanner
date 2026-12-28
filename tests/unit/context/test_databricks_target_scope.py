from __future__ import annotations

import pytest

from datapulse.context.sources.databricks_target_scope import (
    build_distinct_source_systems_query,
    build_scoped_target_ocr_sql,
)
from datapulse.core.check_exceptions import CheckValidationError


def test_distinct_source_system_query_normalizes_mkv() -> None:
    sql = build_distinct_source_systems_query(
        catalog="SDCP_DCMC_DEV",
        mkv_number=" MK-1042 ",
    )
    assert "LOWER(TRIM(CAST(`mkv_number` AS STRING)))" in sql
    assert "RLIKE '^mkv?[- ]*1042$'" in sql


def test_scoped_target_sql_rejects_unknown_environment() -> None:
    with pytest.raises(CheckValidationError):
        build_scoped_target_ocr_sql(
            catalog="SDCP_DCMC_DEV",
            environment="QA",  # type: ignore[arg-type]
            mkv_number="MK1042",
            request_ids=[101],
        )


def test_scoped_target_sql_rejects_invalid_request_ids() -> None:
    with pytest.raises(CheckValidationError):
        build_scoped_target_ocr_sql(
            catalog="SDCP_DCMC_DEV",
            environment="DEV",
            mkv_number="MK1042",
            request_ids=[True],
        )
