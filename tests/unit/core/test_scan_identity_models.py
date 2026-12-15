from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, Severity
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline


def test_run_requires_environment_and_catalog_identity() -> None:
    result = CheckResult(
        check_name="row_count",
        check_type="row_count",
        severity=Severity.CRITICAL,
        status=CheckStatus.PASSED,
        reason_code=None,
        message="passed",
        metrics={},
        duration_ms=1,
    )
    now = datetime(2026, 12, 14, tzinfo=UTC)

    with pytest.raises(ValidationError):
        Run.from_results(
            suite_name="scanner_suite",
            dataset_name="stability_results",
            spec_sha256="a" * 64,
            started_at=now,
            finished_at=now,
            results=(result,),
        )

    run = Run.from_results(
        suite_name="scanner_suite",
        dataset_name="stability_results",
        environment="TEST",
        catalog="sdcp_dcmc_test",
        spec_sha256="a" * 64,
        started_at=now,
        finished_at=now,
        results=(result,),
    )
    assert run.environment == "TEST"
    assert run.catalog == "sdcp_dcmc_test"


def test_schema_baseline_requires_environment_and_catalog_identity() -> None:
    now = datetime(2026, 12, 14, tzinfo=UTC)

    with pytest.raises(ValidationError):
        SchemaBaseline(
            dataset_name="stability_results",
            version=1,
            origin=BaselineOrigin.AUTO_FIRST_RUN,
            columns=(ColumnSchema(name="mkv_number", dtype="VARCHAR", stats={}),),
            created_at=now,
            created_by="test",
        )

    baseline = SchemaBaseline(
        dataset_name="stability_results",
        environment="TEST",
        catalog="sdcp_dcmc_test",
        version=1,
        origin=BaselineOrigin.AUTO_FIRST_RUN,
        columns=(ColumnSchema(name="mkv_number", dtype="VARCHAR", stats={}),),
        created_at=now,
        created_by="test",
    )
    assert baseline.environment == "TEST"
    assert baseline.catalog == "sdcp_dcmc_test"
