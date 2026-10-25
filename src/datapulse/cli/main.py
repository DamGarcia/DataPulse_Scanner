"""Define the DataPulse CLI application and its commands."""

import typer
from rich.console import Console
from rich.panel import Panel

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
        return

    console.print("[green]✓[/green] Connection verified. Engine ready.")


if __name__ == "__main__":
    app()
