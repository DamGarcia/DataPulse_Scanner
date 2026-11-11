"""Execution orchestrator and HTML report generator leveraging package-scoped Jinja2 templates."""

from __future__ import annotations

import datetime
import uuid

import duckdb
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, Severity
from datapulse.core.results import CheckResult
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext


class HealthRunner:
    """Orchestrates DuckDB execution context initialization, rule evaluation, and report generation."""

    def __init__(
        self, suite_name: str, target_path: str, checks: list[BaseCheck]
    ) -> None:
        self.suite_name = suite_name
        self.target_path = target_path
        self.checks = checks
        self.connection = duckdb.connect(database=":memory:")

        # Initialize Jinja2 environment using PackageLoader to point to datapulse.presentation.templates
        self._jinja_env = Environment(
            loader=PackageLoader("datapulse", "presentation/templates"),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def close(self) -> None:
        """Deterministically closes the DuckDB connection to release resources."""
        if self.connection:
            try:
                self.connection.close()
            except Exception:
                pass

    def __enter__(self) -> HealthRunner:
        """Enables context manager protocol for deterministic connection lifecycle management."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Guarantees connection cleanup on exit from context block."""
        self.close()

    def run(self) -> tuple[int, list[CheckResult], str]:
        """Executes the validation suite against the target dataset and builds health outputs."""
        view_name = f"target_{uuid.uuid4().hex[:8]}"

        try:
            # Register zero-copy DuckDB virtual view over file target
            if self.target_path.endswith(".parquet"):
                self.connection.execute(
                    f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{self.target_path}')"
                )
            else:
                self.connection.execute(
                    f"CREATE VIEW {view_name} AS SELECT * FROM read_csv_auto('{self.target_path}')"
                )

            # Standardize execution context on QualityGateExecutionContext
            context = QualityGateExecutionContext(
                duckdb_connection=self.connection,
                virtual_table_identifier=view_name,
                suite_specification=None,
                dataset_identifier=self.target_path,
                tabular_dataframe=pd.DataFrame(),
            )

            results: list[CheckResult] = []
            has_critical_failure = False
            has_error = False

            # Delegate validation lifecycle, timing, and exception mapping to BaseCheck.evaluate()
            for check in self.checks:
                res = check.evaluate(context)
                results.append(res)

                if res.status == CheckStatus.ERROR:
                    has_error = True
                elif (
                    res.status == CheckStatus.FAILED
                    and res.severity == Severity.CRITICAL
                ):
                    has_critical_failure = True

            # Calculate POSIX exit code contract: 2 = Error, 1 = Critical Failure, 0 = OK/Warning
            exit_code = 2 if has_error else (1 if has_critical_failure else 0)

            # Keep reporting strictly independent of execution contract via pure template rendering
            html_report = self._render_html(results, exit_code)

            return exit_code, results, html_report

        finally:
            # Ensure view teardown or session cleanup if needed
            pass

    def _render_html(self, results: list[CheckResult], exit_code: int) -> str:
        """Loads and renders the health_report.html template with canonical CheckResult metrics."""
        total_duration = sum(r.duration_ms for r in results)

        # Load template from datapulse.presentation.templates package folder
        template = self._jinja_env.get_template("health_report.html")

        return template.render(
            suite_name=self.suite_name,
            target_path=self.target_path,
            exit_code=exit_code,
            results=results,
            total_duration_ms=total_duration,
            execution_timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        )
