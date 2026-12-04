"""DataPulse CLI: thin presentation layer over ExecutionEngine.

Flow: load_suite -> ExecutionEngine.execute_suite -> render Run -> exit with the
POSIX integer derived from the domain ExitCode. No validation or fail-fast logic lives here.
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
from datapulse.runner.orchestrator_engine import ExecutionEngine
from datapulse.spec.yaml_loader import load_suite

app = typer.Typer(
    name="datapulse",
    help="Developer-first out-of-core data quality and observability platform.",
    add_completion=False,
)
# Reports -> stdout, diagnostics -> stderr, so CI can capture them separately.
console = Console()
err_console = Console(stderr=True)

# "orange" is not a valid Rich color name and raises at render time; "dark_orange" is.
_STATUS_STYLE: Final[Mapping[CheckStatus, str]] = MappingProxyType(
    {
        CheckStatus.PASSED: "green",
        CheckStatus.FAILED: "dark_orange",
        CheckStatus.ERROR: "bold red",
    }
)


def _to_posix(code: ExitCode) -> int:
    """Translate a domain ExitCode to a process exit status."""
    # common.py owns the mapping (single source of truth). Fail closed: if it ever
    # rejects a code, block the pipeline with RUN_ERROR instead of passing it.
    try:
        return code.to_int()
    except ValueError:
        return ExitCode.RUN_ERROR.to_int()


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

    # Under fail-fast, len(results) < planned_checks is the only trace of skipped checks.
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
    raise typer.Exit(code=_to_posix(ExitCode.OK))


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
    """Run a data-quality suite from a YAML configuration (local execution)."""

    # Stage 1: configuration boundary. load_suite normalizes all failures to ValueError.
    try:
        suite = load_suite(config_path)
    except ValueError as exc:
        err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc

    if dry_run:
        console.print(
            f"[green]✓[/green] Suite [bold]{suite.name}[/bold] is valid: "
            f"{len(suite.checks)} checks against dataset [bold]{suite.dataset.name}[/bold]."
        )
        raise typer.Exit(code=_to_posix(ExitCode.OK))

    # Stage 2: execution. The engine turns per-check faults into ERROR results; anything
    # escaping (policy rejection, loader/view registration, DuckDB faults, or an empty
    # Run failing its min_length=1 invariant) is a run-level fault.
    # ExecutionEngine() deliberately uses its secure defaults (UNTRUSTED_USER SQL author,
    # default path/provenance policies): the CLI must not loosen them implicitly.
    try:
        outcome = ExecutionEngine().execute_suite(suite, fail_fast=fail_fast)
    except Exception as exc:  # noqa: BLE001 - last-resort boundary, mapped to RUN_ERROR
        # Type name matters: DuckDB/Pydantic messages are cryptic without it.
        err_console.print(
            f"[bold red]Execution engine error ({type(exc).__name__}):[/bold red] {exc}"
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc

    # Stage 3: lock the verdict BEFORE rendering. An uncaught render exception would
    # otherwise exit 1 -- identical to CHECKS_FAILED -- and corrupt the gate's meaning.
    exit_status = _to_posix(outcome.exit_code)
    try:
        _render_run(outcome, planned_checks=len(suite.checks))
    except Exception as exc:  # noqa: BLE001 - reporting must never change the verdict
        err_console.print(f"[yellow]Report rendering failed:[/yellow] {exc}")
    raise typer.Exit(code=exit_status)


if __name__ == "__main__":
    app()
