from __future__ import annotations

import datetime
import uuid

import duckdb
from jinja2 import Template

from datapulse.core.checks.check_contract import (
    BaseCheck,
    CheckContext,
    CheckResult,
    CheckStatus,
    Severity,
)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DataPulse Health Report - {{ suite_name }}</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen p-8 font-sans">
    <div class="max-w-6xl mx-auto space-y-6">
        <header class="flex justify-between items-center border-b border-slate-800 pb-6">
            <div>
                <h1 class="text-3xl font-extrabold tracking-tight text-indigo-400">DataPulse Health Report</h1>
                <p class="text-sm text-slate-400 mt-1">Suite: <span class="font-mono text-slate-200">{{ suite_name }}</span> | Target: <span class="font-mono text-slate-200">{{ target_path }}</span></p>
            </div>
            <div class="text-right">
                <span class="inline-flex px-3 py-1 rounded-full text-xs font-semibold {{ 'bg-emerald-950 text-emerald-400 border border-emerald-800' if exit_code == 0 else 'bg-rose-950 text-rose-400 border border-rose-800' }}">
                    POSIX Exit Code: {{ exit_code }}
                </span>
                <p class="text-xs text-slate-500 mt-1">{{ execution_timestamp }}</p>
            </div>
        </header>

        <section class="grid grid-cols-4 gap-4">
            <div class="bg-slate-900 border border-slate-800 p-4 rounded-xl">
                <p class="text-xs font-medium text-slate-400 uppercase">Total Checks</p>
                <p class="text-2xl font-bold text-slate-100 mt-1">{{ results|length }}</p>
            </div>
            <div class="bg-slate-900 border border-slate-800 p-4 rounded-xl">
                <p class="text-xs font-medium text-emerald-400 uppercase">Passed</p>
                <p class="text-2xl font-bold text-emerald-400 mt-1">{{ results|selectattr('status', 'equalto', 'PASSED')|list|length }}</p>
            </div>
            <div class="bg-slate-900 border border-slate-800 p-4 rounded-xl">
                <p class="text-xs font-medium text-rose-400 uppercase">Failed</p>
                <p class="text-2xl font-bold text-rose-400 mt-1">{{ results|selectattr('status', 'equalto', 'FAILED')|list|length }}</p>
            </div>
            <div class="bg-slate-900 border border-slate-800 p-4 rounded-xl">
                <p class="text-xs font-medium text-indigo-400 uppercase">Total Latency</p>
                <p class="text-2xl font-bold text-indigo-400 mt-1">{{ "%.2f"|format(total_duration_ms) }} ms</p>
            </div>
        </section>

        <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <table class="w-full text-left text-sm">
                <thead class="bg-slate-800/60 text-slate-400 text-xs uppercase font-mono">
                    <tr>
                        <th class="p-4">Check Name</th>
                        <th class="p-4">Column</th>
                        <th class="p-4">Severity</th>
                        <th class="p-4">Status</th>
                        <th class="p-4">Observed / Threshold</th>
                        <th class="p-4">Duration</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-800 font-mono">
                    {% for r in results %}
                    <tr class="hover:bg-slate-800/30">
                        <td class="p-4 font-semibold text-slate-200">{{ r.check_name }}</td>
                        <td class="p-4 text-slate-400">{{ r.column_name or '-' }}</td>
                        <td class="p-4">
                            <span class="px-2 py-0.5 rounded text-xs {{ 'text-rose-400 bg-rose-950/60' if r.severity == 'CRITICAL' else 'text-amber-400 bg-amber-950/60' }}">{{ r.severity }}</span>
                        </td>
                        <td class="p-4">
                            <span class="px-2 py-0.5 rounded text-xs font-semibold {{ 'text-emerald-400 bg-emerald-950/60' if r.status == 'PASSED' else 'text-rose-400 bg-rose-950/60' }}">{{ r.status }}</span>
                        </td>
                        <td class="p-4 text-slate-300">{{ r.observed_metric if r.observed_metric is not none else 'N/A' }} / {{ r.expected_threshold if r.expected_threshold is not none else 'N/A' }}</td>
                        <td class="p-4 text-slate-400">{{ "%.2f"|format(r.duration_ms) }} ms</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""


class HealthRunner:
    def __init__(
        self, suite_name: str, target_path: str, checks: list[BaseCheck]
    ) -> None:
        self.suite_name = suite_name
        self.target_path = target_path
        self.checks = checks
        self.connection = duckdb.connect(database=":memory:")

    def run(self) -> tuple[int, list[CheckResult], str]:
        view_name = f"target_{uuid.uuid4().hex[:8]}"

        # Zero-copy DuckDB view registration
        if self.target_path.endswith(".parquet"):
            self.connection.execute(
                f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{self.target_path}')"
            )
        else:
            self.connection.execute(
                f"CREATE VIEW {view_name} AS SELECT * FROM read_csv_auto('{self.target_path}')"
            )

        context = CheckContext(
            connection=self.connection,
            view_name=view_name,
            target_path=self.target_path,
        )
        results: list[CheckResult] = []
        has_critical_failure = False
        has_error = False

        for check in self.checks:
            try:
                if not check.pre_check(context):
                    raise RuntimeError(f"Pre-check failed for {check.name}")
                res = check.execute(context)
                res = check.post_check(context, res)
                results.append(res)
                if (
                    res.status == CheckStatus.FAILED
                    and res.severity == Severity.CRITICAL
                ):
                    has_critical_failure = True
            except Exception as err:
                has_error = True
                results.append(
                    CheckResult(
                        check_name=check.name,
                        column_name=None,
                        severity=check.severity,
                        status=CheckStatus.ERROR,
                        observed_metric=None,
                        expected_threshold=None,
                        diagnostics={"error": str(err)},
                        duration_ms=0.0,
                    )
                )

        exit_code = 2 if has_error else (1 if has_critical_failure else 0)
        html_report = self._render_html(results, exit_code)
        return exit_code, results, html_report

    def _render_html(self, results: list[CheckResult], exit_code: int) -> str:
        total_duration = sum(r.duration_ms for r in results)
        template = Template(HTML_TEMPLATE)
        return template.render(
            suite_name=self.suite_name,
            target_path=self.target_path,
            exit_code=exit_code,
            results=results,
            total_duration_ms=total_duration,
            execution_timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        )
