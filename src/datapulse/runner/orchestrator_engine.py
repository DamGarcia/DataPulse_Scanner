"""DataPulse CLI: thin presentation layer over QualityGateExecutionContext.

The CLI loads a suite, delegates execution, renders the Run, and translates the
domain ExitCode into a POSIX integer. It contains no validation or fail-fast logic.
"""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from datapulse.core.check_result import Run
from datapulse.core.common import CheckStatus, ExitCode
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.yaml_loader import load_suite

app = typer.Typer(
    name="datapulse",
    help="Developer-first out-of-core data quality and observability platform.",
    add_completion=False,
)
# Diagnostics go to stderr so CI can capture reports (stdout) separately from errors.
console = Console()
err_console = Console(stderr=True)

# ExitCode is a StrEnum (domain vocabulary), so the POSIX integers are mapped explicitly here.
_POSIX_EXIT: Final[Mapping[ExitCode, int]] = MappingProxyType(
    {
        ExitCode.OK: 0,
        ExitCode.CHECKS_FAILED: 1,
        ExitCode.RUN_ERROR: 2,
    }
)
_FALLBACK_EXIT: Final[int] = _POSIX_EXIT[ExitCode.RUN_ERROR]

_STATUS_STYLE: Final[Mapping[CheckStatus, str]] = MappingProxyType(
    {
        CheckStatus.PASSED: "green",
        CheckStatus.FAILED: "orange",
        CheckStatus.ERROR: "bold red",
    }
)


def _to_posix(code: ExitCode) -> int:
    """Translate a domain ExitCode to a process exit status."""
    # Fail closed: an unmapped code must block a pipeline, never pass it.
    return _POSIX_EXIT.get(code, _FALLBACK_EXIT)


def _render_run(run: Run, planned_checks: int) -> None:
    """Print a per-check table and a summary that exposes skipped checks."""
    table = Table(title=f"Suite: {run.suite_name}  ·  Dataset: {run.dataset_name}")
    for column in ("Check", "Severity", "Status", "Reason", "ms"):
        table.add_column(column)

    for r in run.results:
        style = _STATUS_STYLE[r.status]
        table.add_row(
            r.check_name,
            r.severity.value,
            f"[{style}]{r.status.value}[/{style}]",
            r.reason_code.value if r.reason_code else "-",
            str(r.duration_ms),
        )
    console.print(table)

    # With fail-fast, len(results) < planned_checks is the only trace of skipped checks.
    skipped = planned_checks - len(run.results)
    if skipped > 0:
        console.print(
            f"[yellow]{skipped} of {planned_checks} checks were NOT executed "
            f"(fail-fast stopped the run).[/yellow]"
        )


@app.command()
def version() -> None:
    """Display current DataPulse engine version."""
    console.print(
        Panel.fit(
            "[bold cyan]DataPulse[/bold cyan] Engine [green]v0.1.0[/green]\n"
            "[dim]Out-of-core Data Quality & Observability Gate[/dim]",
            border_style="cyan",
        )
    )
    raise typer.Exit(code=_POSIX_EXIT[ExitCode.OK])


@app.command()
def run(
    config_path: Path = typer.Argument(
        ...,
        help="Path to the YAML suite configuration file.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    fail_fast: bool = typer.Option(
        False,
        "--fail-fast",
        help="Stop after the first check that ends in ERROR (infrastructure/engine faults). "
        "Data-quality FAILED results do not stop the run.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate the suite configuration without executing any checks.",
    ),
) -> None:
    """Run a data-quality suite from a YAML configuration."""

    # Stage 1: configuration boundary. load_suite normalizes all failures to ValueError.
    try:
        suite = load_suite(config_path)
    except ValueError as exc:
        err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(code=_POSIX_EXIT[ExitCode.RUN_ERROR]) from exc

    if dry_run:
        console.print(
            f"[green]✓[/green] Suite [bold]{suite.name}[/bold] is valid: "
            f"{len(suite.checks)} checks against dataset [bold]{suite.dataset.name}[/bold]."
        )
        raise typer.Exit(code=_POSIX_EXIT[ExitCode.OK])

    # Stage 2: execution. The engine converts per-check faults into ERROR results;
    # anything that still escapes (e.g. data source cannot be opened) is a run-level fault.
    try:
        outcome = QualityGateExecutionContext().execute_suite(suite, fail_fast=fail_fast)
    except Exception as exc:  # noqa: BLE001 - last-resort boundary, mapped to RUN_ERROR
        err_console.print(f"[bold red]Execution engine error:[/bold red] {exc}")
        raise typer.Exit(code=_POSIX_EXIT[ExitCode.RUN_ERROR]) from exc

    # Stage 3: report, then exit with the code the domain model already derived.
    _render_run(outcome, planned_checks=len(suite.checks))
    raise typer.Exit(code=_to_posix(outcome.exit_code))


if __name__ == "__main__":
    app()
