from __future__ import annotations

import tempfile
from pathlib import Path
import duckdb
from datapulse.checks.base import CheckStatus, Severity
from datapulse.checks.builtin import NullRatioCheck
from src.datapulse.core.services.reporting.runner import HealthRunner

def test_health_runner_pass_and_html_generation() -> None:
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        f.write("id,value\n1,10\n2,20\n3,30\n")
        csv_path = f.name

    try:
        runner = HealthRunner(
            suite_name="test_suite",
            target_path=csv_path,
            checks=[NullRatioCheck(column="value", max_null_ratio=0.0, severity=Severity.CRITICAL)],
        )
        exit_code, results, html = runner.run()

        assert exit_code == 0
        assert len(results) == 1
        assert results[0].status == CheckStatus.PASSED
        assert "<title>DataPulse Health Report - test_suite</title>" in html
        assert "POSIX Exit Code: 0" in html
    finally:
        Path(csv_path).unlink(missing_ok=True)
