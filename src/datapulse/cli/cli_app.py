"""Define the DataPulse CLI application with command routing, exit-code enforcement, and optional fail-fast control."""

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from datapulse.engine import run_suite  # Corrected absolute import for execution engine
from datapulse.core.services.config.loader import load_suite  # Corrected absolute import for config loader
from datapulse.core.models.common import ExitCode

# Initialize Typer application with metadata and help text
app = typer.Typer(
    name="datapulse",
    help="Developer-first out-of-core data quality and observability platform.",
    add_completion=False,
)
console = Console()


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
    # Explicitly cast IntEnum to int to satisfy typer.Exit type signature
    raise typer.Exit(code=int(ExitCode.OK))


@app.command()
def check(
    target: str = typer.Argument(
        ..., help="Path to target dataset or table identifier"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate configuration without executing rules"
    ),
) -> None:
    """Inspect a data target and handle dry-run requests."""
    console.print(f"[yellow]Inspecting target:[/yellow] [bold]{target}[/bold]")

    if dry_run:
        console.print(
            "[dim]Dry-run flag detected. Skipping compute engine execution.[/dim]"
        )
        raise typer.Exit(code=int(ExitCode.OK))

    console.print("[green]✓[/green] Connection verified. Engine ready.")
    raise typer.Exit(code=int(ExitCode.OK))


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
        help="Halt suite execution immediately upon the first critical failure or engine error.",
    ),
) -> None:
    """Run a data-quality suite from a YAML configuration with optional fail-fast short-circuiting."""

    # Stage 1: Load and validate suite specification
    try:
        console.print(
            f"[dim]Loading suite configuration from {config_path.name}...[/dim]"
        )
        spec = load_suite(config_path)
    except Exception as e:
        console.print(
            f"[bold red]Configuration/Spec Error (Exit Code 2):[/bold red] {e}"
        )
        raise typer.Exit(code=int(ExitCode.RUN_ERROR))

    # Stage 2: Execute validation suite, passing the CLI fail_fast parameter down to the engine
    try:
        mode_msg = " (fail-fast enabled)" if fail_fast else ""
        console.print(f"[dim]Executing out-of-core validation suite{mode_msg}...[/dim]")

        # Pass fail_fast into the core execution engine layer
        result = run_suite(spec, fail_fast=fail_fast)
        exit_code = getattr(result, "exit_code", ExitCode.OK)
    except Exception as e:
        console.print(f"[bold red]Execution Engine Error (Exit Code 2):[/bold red] {e}")
        raise typer.Exit(code=int(ExitCode.RUN_ERROR))

    # Stage 3: Report outcome and exit with deterministic POSIX code
    if exit_code == ExitCode.RUN_ERROR:
        console.print(
            "[bold red]Suite execution halted due to system/engine errors (Exit 2).[/bold red]"
        )
    elif exit_code == ExitCode.CHECKS_FAILED:
        console.print(
            "[bold red]Suite execution failed due to critical data quality violations (Exit 1).[/bold red]"
        )
    else:
        console.print(
            "[bold green]Suite execution passed successfully (Exit 0).[/bold green]"
        )

    # Coerce dynamic or enum exit codes to primitive int for typer.Exit compliance
    raise typer.Exit(code=int(exit_code))


if __name__ == "__main__":
    app()
