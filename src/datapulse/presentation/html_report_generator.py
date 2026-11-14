"""HTML report generator leveraging package-scoped Jinja2 templates."""

from __future__ import annotations

import datetime

from jinja2 import Environment, PackageLoader, select_autoescape

from datapulse.core.common import CheckStatus, Severity
from datapulse.core.results import CheckResult


class HtmlReportGenerator:
    """Solely responsible for rendering validation suite results into an HTML report string."""

    def __init__(self, suite_name: str, target_path: str) -> None:
        self.suite_name = suite_name
        self.target_path = target_path

        # Initialize Jinja2 environment using PackageLoader to point to datapulse.presentation.templates
        self._jinja_env = Environment(
            loader=PackageLoader("datapulse", "presentation/templates"),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def generate(self, results: list[CheckResult], exit_code: int) -> str:
        """Loads and renders the health_report.html template with canonical CheckResult metrics."""
        # Aggregate total execution duration across all completed check evaluations
        total_duration = sum(r.duration_ms for r in results)

        # Load template from datapulse.presentation.templates package folder
        template = self._jinja_env.get_template("health_report.html")

        # Render and return the finalized HTML report string
        return template.render(
            suite_name=self.suite_name,
            target_path=self.target_path,
            exit_code=exit_code,
            results=results,
            total_duration_ms=total_duration,
            execution_timestamp=datetime.datetime.now(
                datetime.UTC
            ).isoformat(),
        )
