"""DataPulse CLI: thin presentation layer over SuiteRunCoordinator.

Flow: load_suite -> dry-run CheckRegistry preflight -> exit, or
SuiteRunCoordinator.execute_and_persist -> render Run -> exit with the POSIX integer
derived from the domain ExitCode.
"""

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from datapulse.cli.console_output import safe_console_print
from datapulse.context.sources.duckdb_source import (
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
)
from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
from datapulse.coordinator.runner_coordinator import (
    CoordinatedRunResult,
    SuiteRunCoordinator,
)
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.check_result import CheckResult, Run
from datapulse.core.common import CheckStatus, ExitCode
from datapulse.core.registry import DuplicateRegistrationError
from datapulse.ledger.ledger_target import (
    approve_ledger_target,
    migrate_approved_ledger,
)
from datapulse.ledger.postgres_audit_ledger import (
    PostgresAuditLedgerRepository,
    resolve_postgres_dsn,
)
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.dataset_loader import DatasetLoaderRegistry, DuckDBDatasetLoader
from datapulse.spec.specifications import DuckDBDatasetSpec
from datapulse.spec.yaml_loader import load_suite
from datapulse.ui.scanner_profile import load_scanner_profile

app = typer.Typer(
    name="datapulse",
    help="Developer-first out-of-core data quality and observability platform.",
    add_completion=False,
)
ledger_app = typer.Typer(
    name="ledger",
    help="PostgreSQL audit ledger operations.",
)
app.add_typer(ledger_app)
# Reports -> stdout, diagnostics -> stderr, so CI can capture them separately.
console = Console()
err_console = Console(stderr=True)


_STATUS_STYLE: Final[Mapping[CheckStatus, str]] = MappingProxyType(
    {
        CheckStatus.PASSED: "green",
        CheckStatus.FAILED: "dark_orange",
        CheckStatus.ERROR: "bold red",
        CheckStatus.SKIPPED: "dim",
    }
)


def _to_posix(code: ExitCode) -> int:
    """Translate a domain ExitCode to a process exit status."""
    try:
        return code.to_int()
    except ValueError:
        return ExitCode.RUN_ERROR.to_int()


def _render_run(outcome: CoordinatedRunResult, planned_checks: int) -> None:
    """Print run metadata, per-check results, and persisted artifact paths."""
    run_result: Run = outcome.run
    table = Table(
        title=(
            f"Suite: {run_result.suite_name}  ·  "
            f"Dataset: {run_result.dataset_name}  ·  "
            f"Run: {run_result.run_id}"
        )
    )
    for column in ("Check", "Severity", "Status", "Reason", "ms"):
        table.add_column(column)

    logical_groups: dict[
        str,
        tuple[CheckResult | None, list[tuple[str, CheckResult]]],
    ] = {}
    for result in run_result.results:
        role = result.metrics.get("scan_relation_role")

        if role == "approved":
            suffix = "__approved"
            logical_name = (
                result.check_name[: -len(suffix)]
                if result.check_name.endswith(suffix)
                else result.check_name
            )
        else:
            logical_name = result.check_name

        if role not in {"approved", "unapproved_target"}:
            logical_groups[logical_name] = (result, [])
            continue

        _, relations = logical_groups.setdefault(logical_name, (None, []))
        relations.append(
            (
                "baseline relation" if role == "approved" else "target relation",
                result,
            )
        )

    relation_order = {"baseline relation": 0, "target relation": 1}
    for logical_name, (header, relations) in logical_groups.items():
        if relations:
            table.add_row(
                logical_name,
                relations[0][1].severity.value,
                "-",
                "-",
                "-",
            )
            for relation_row in sorted(
                relations,
                key=lambda row: relation_order[row[0]],
            ):
                relation_label, result = relation_row
                style = _STATUS_STYLE[result.status]
                table.add_row(
                    f"  {relation_label}",
                    result.severity.value,
                    f"[{style}]{result.status.value}[/{style}]",
                    result.reason_code.value if result.reason_code else "-",
                    str(result.duration_ms),
                )
        else:
            if header is None:
                continue
            style = _STATUS_STYLE[header.status]
            table.add_row(
                header.check_name,
                header.severity.value,
                f"[{style}]{header.status.value}[/{style}]",
                header.reason_code.value if header.reason_code else "-",
                str(header.duration_ms),
            )
    safe_console_print(console, table)

    missing_results = planned_checks - len(logical_groups)
    if missing_results > 0:
        safe_console_print(
            console,
            f"[yellow]{missing_results} of {planned_checks} checks have no result.[/yellow]",
        )

    safe_console_print(console, "[dim]Audit ledger persisted:[/dim] PostgreSQL")
    if outcome.artifacts.html_path is not None:
        safe_console_print(
            console, f"[dim]HTML report written:[/dim] {outcome.artifacts.html_path}"
        )
    if outcome.artifacts.json_paths:
        safe_console_print(
            console,
            f"[dim]JSON check artifacts ({len(outcome.artifacts.json_paths)}):[/dim] "
            f"{outcome.artifacts.json_paths[0].parent}",
        )


@app.command()
def version() -> None:
    """Display current DataPulse engine version."""
    safe_console_print(
        console,
        Panel.fit(
            "[bold cyan]DataPulse[/bold cyan] Engine [green]v0.2.0[/green]\n"
            "[dim]Out-of-core Data Quality & Observability Gate[/dim]",
            border_style="cyan",
        ),
    )
    raise typer.Exit(code=_to_posix(ExitCode.OK))


@ledger_app.command("migrate")
def migrate_ledger(
    postgres_dsn: str | None = typer.Option(
        None,
        "--postgres-dsn",
        envvar="DATAPULSE_POSTGRES_DSN",
        help="PostgreSQL DSN for the shared audit ledger.",
    ),
    env_file: Path = typer.Option(
        Path(".env"),
        "--env-file",
        help="Local env file with DATAPULSE_POSTGRES_DSN or DB_* settings.",
    ),
    ledger_policy: Path | None = typer.Option(
        None,
        "--ledger-policy",
        help="Reviewed YAML policy used to set and verify the stable ledger identity.",
        resolve_path=True,
    ),
) -> None:
    """Apply the packaged PostgreSQL ledger DDL explicitly."""
    try:
        postgres_dsn = resolve_postgres_dsn(postgres_dsn, env_file=env_file)
    except CheckConfigurationError as exc:
        safe_console_print(
            err_console, f"[bold red]Ledger configuration error:[/bold red] {exc}"
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc
    if not postgres_dsn or not postgres_dsn.strip():
        safe_console_print(
            err_console,
            "[bold red]PostgreSQL audit ledger configuration is required[/bold red]",
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR))
    if ledger_policy is None:
        safe_console_print(
            err_console, "[bold red]Ledger target policy is required[/bold red]"
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR))
    try:
        ledger = PostgresAuditLedgerRepository(postgres_dsn)
        migrate_approved_ledger(ledger, ledger_policy)
        safe_console_print(
            console, "[green]✓[/green] PostgreSQL audit ledger migrated."
        )
    except Exception as exc:
        safe_console_print(
            err_console,
            f"[bold red]Ledger migration error ({type(exc).__name__}):[/bold red] {exc}",
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc


@ledger_app.command("activate-profile")
def activate_profile(
    profile_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Reviewed, version-controlled scanner profile YAML.",
    ),
    revision: str = typer.Option(
        ...,
        "--revision",
        help="Approved source-control revision identifier for this profile.",
    ),
    postgres_dsn: str | None = typer.Option(
        None,
        "--postgres-dsn",
        envvar="DATAPULSE_POSTGRES_DSN",
        help="PostgreSQL DSN for the shared audit ledger.",
    ),
    env_file: Path = typer.Option(
        Path(".env"),
        "--env-file",
        help="Local env file with DATAPULSE_POSTGRES_DSN or DB_* settings.",
    ),
    ledger_policy: Path | None = typer.Option(
        None,
        "--ledger-policy",
        help="Reviewed YAML policy for the approved shared PostgreSQL ledger.",
        resolve_path=True,
    ),
) -> None:
    """Activate the reviewed profile hash through the restricted PostgreSQL publisher function."""
    try:
        postgres_dsn = resolve_postgres_dsn(postgres_dsn, env_file=env_file)
        if not postgres_dsn:
            raise CheckConfigurationError(
                "PostgreSQL DSN is required to activate a scanner profile."
            )
        if ledger_policy is None:
            raise CheckConfigurationError(
                "Ledger target policy is required to activate a scanner profile."
            )
        ledger = approve_ledger_target(
            PostgresAuditLedgerRepository(postgres_dsn),
            ledger_policy,
        )
        profile, content_sha256 = load_scanner_profile(profile_path)
        ledger.activate_scanner_profile(
            profile.profile_name,
            content_sha256,
            revision,
        )
        safe_console_print(
            console,
            f"[green]Activated profile {profile.profile_name!r} at revision {revision}.[/green]",
        )
    except (CheckConfigurationError, CheckExecutionError) as exc:
        safe_console_print(
            err_console, f"[bold red]Profile activation error:[/bold red] {exc}"
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc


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
        help="Validate the suite and resolve check types without executing checks.",
    ),
    baseline_update: bool = typer.Option(
        False,
        "--baseline-update",
        help="Create the next explicit baseline version atomically with this run.",
    ),
    environment: str = typer.Option(
        "DEV",
        "--environment",
        help="Target environment: DEV, TEST, UAT, or PROD.",
    ),
    catalog: str = typer.Option(
        "LOCAL",
        "--catalog",
        help="Unity Catalog name or LOCAL for local fixtures.",
    ),
    postgres_dsn: str | None = typer.Option(
        None,
        "--postgres-dsn",
        envvar="DATAPULSE_POSTGRES_DSN",
        help="PostgreSQL DSN for the shared audit ledger.",
    ),
    env_file: Path = typer.Option(
        Path(".env"),
        "--env-file",
        help="Local env file with DATAPULSE_POSTGRES_DSN or DB_* settings.",
    ),
    ledger_policy: Path | None = typer.Option(
        None,
        "--ledger-policy",
        help="Reviewed YAML policy for the approved shared PostgreSQL ledger.",
        resolve_path=True,
    ),
    html_report: Path | None = typer.Option(
        None,
        "--html-report",
        help="Optional output path to write a finalized HTML health report.",
        resolve_path=True,
    ),
    json_dir: Path | None = typer.Option(
        None,
        "--json-dir",
        help="Optional directory to write per-check JSON status artifacts.",
        resolve_path=True,
    ),
    baseline_db: Path | None = typer.Option(
        None,
        "--baseline-db",
        help=(
            "Optional read-only local DuckDB database containing baseline tables "
            "(e.g., stability_results)."
        ),
        resolve_path=True,
    ),
    baseline_table: str = typer.Option(
        "stability_results",
        "--baseline-table",
        help="Baseline table name inside --baseline-db.",
    ),
    baseline_sha256: str | None = typer.Option(
        None,
        "--baseline-sha256",
        help="Expected SHA-256 hex digest of --baseline-db for provenance verification.",
    ),
    dataset_sha256: str | None = typer.Option(
        None,
        "--dataset-sha256",
        help="Expected SHA-256 hex digest of the primary DuckDB database.",
    ),
) -> None:
    """Run a data-quality suite from a YAML configuration and record it in the audit ledger."""
    # Stage 1: configuration boundary.
    try:
        suite = load_suite(config_path)
    except ValueError as exc:
        safe_console_print(
            err_console, f"[bold red]Configuration error:[/bold red] {exc}"
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc

    if dry_run:
        try:
            resolution_issues = CheckRegistry().validate_specs(suite.checks)
        except DuplicateRegistrationError as exc:
            safe_console_print(
                err_console, "Suite preflight failed:", str(exc), markup=False
            )
            raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc
        if resolution_issues:
            safe_console_print(
                err_console,
                f"[bold red]Suite preflight failed:[/bold red] {config_path.name}",
            )
            for issue in resolution_issues:
                safe_console_print(
                    err_console,
                    f"  checks[{issue.check_name!r}].type "
                    f"({issue.check_type!r}): {issue.reason_code.value} - "
                    f"{issue.message}",
                )
            raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR))

        exit_code = _to_posix(ExitCode.OK)
        safe_console_print(
            console,
            f"[green]✓[/green] Suite [bold]{suite.name}[/bold] is valid: "
            f"{len(suite.checks)} checks against dataset [bold]{suite.dataset.name}[/bold]."
            f"\n[dim](exit code {exit_code})[/dim]",
        )
        raise typer.Exit(code=_to_posix(ExitCode.OK))

    # Stage 2: execution + mandatory GxP audit ledger persistence.
    try:
        postgres_dsn = resolve_postgres_dsn(postgres_dsn, env_file=env_file)
        if not postgres_dsn or not postgres_dsn.strip():
            raise ValueError(
                "PostgreSQL audit ledger configuration is required: "
                "provide --postgres-dsn or DATAPULSE_POSTGRES_DSN."
            )
        if ledger_policy is None:
            raise ValueError(
                "Ledger target policy is required: provide --ledger-policy."
            )
        ledger = approve_ledger_target(
            PostgresAuditLedgerRepository(postgres_dsn),
            ledger_policy,
        )

        primary_database = (
            suite.dataset.database
            if isinstance(suite.dataset, DuckDBDatasetSpec)
            else None
        )
        primary_is_external_duckdb = primary_database is not None

        # The current CheckExecutionEngine uses one provenance configuration for all
        # DuckDB sources. Do not silently apply one database's hash to another.
        if primary_is_external_duckdb and baseline_db is not None:
            raise ValueError(
                "A primary DuckDB database and a separate --baseline-db cannot "
                "currently use independent provenance settings. Run without "
                "--baseline-db or configure separate source policies first."
            )

        engine_kwargs: dict[str, Any] = {
            "audit_ledger": ledger,
            "baseline_update": baseline_update,
            "environment": environment,
            "catalog": catalog,
        }

        sql_policy = SqlExecutionPolicy()
        path_policy = DatabasePathPolicy()
        provenance_policy = DatabaseProvenancePolicy()
        source_producer: str | None = None
        expected_sha256: str | None = None
        baseline_spec = None

        if primary_is_external_duckdb:
            if not dataset_sha256:
                raise ValueError(
                    "A primary DuckDB dataset requires --dataset-sha256 "
                    "because SHA-256 provenance verification is enabled."
                )

            assert primary_database is not None
            primary_db = Path(primary_database).expanduser()

            path_policy = DatabasePathPolicy(
                approved_directories=(primary_db.parent,),
                allow_symlinks=False,
                allowed_extensions=frozenset({".duckdb", ".db"}),
            )

            provenance_policy = DatabaseProvenancePolicy(
                allow_external_databases=True,
                approved_producers=frozenset({"dbeaver_sql_csv_import"}),
                require_approved_producer=True,
                require_sha256_verification=True,
                reject_world_writable=False,
                reject_group_writable=False,
                allowed_owner_uids=None,
                allow_read_write_attach=False,
            )

            source_producer = "dbeaver_sql_csv_import"
            expected_sha256 = dataset_sha256

        elif baseline_db is not None:
            path_policy = DatabasePathPolicy(
                approved_directories=(baseline_db.parent,),
                allow_symlinks=False,
                allowed_extensions=frozenset({".duckdb", ".db"}),
            )

            provenance_policy = DatabaseProvenancePolicy(
                allow_external_databases=True,
                approved_producers=frozenset({"local_dev_dbeaver"}),
                require_approved_producer=True,
                require_sha256_verification=True,
                reject_world_writable=False,
                reject_group_writable=False,
                allowed_owner_uids=None,
                allow_read_write_attach=False,
            )

            baseline_spec = DuckDBDatasetSpec(
                name="baseline_duckdb",
                database=baseline_db,
                schema="main",
                table_name=baseline_table,
                read_only=True,
            )

            source_producer = "local_dev_dbeaver"
            expected_sha256 = baseline_sha256
            engine_kwargs["baseline_duckdb_spec"] = baseline_spec

        loader_registry = DatasetLoaderRegistry()
        loader_registry.register(
            DuckDBDatasetSpec,
            partial(
                DuckDBDatasetLoader,
                sql_policy=sql_policy,
                author_trust_level=SqlAuthorTrustLevel.UNTRUSTED_USER,
                path_policy=path_policy,
                provenance_policy=provenance_policy,
                source_producer=source_producer,
                expected_sha256=expected_sha256,
            ),
            allow_override=True,
        )
        engine_kwargs.update(
            loader_registry=loader_registry,
            max_execution_seconds=sql_policy.max_execution_seconds,
        )

        engine = CheckExecutionEngine(**engine_kwargs)

        coordinator = SuiteRunCoordinator(
            engine=engine,
            audit_ledger=ledger,
        )

        outcome = coordinator.execute_and_persist(
            suite,
            fail_fast=fail_fast,
            html_report_path=html_report,
            json_reports_dir=json_dir,
        )
    except Exception as exc:  # noqa: BLE001 - engine or ledger failure maps to RUN_ERROR
        safe_console_print(
            err_console,
            f"[bold red]Execution/ledger error ({type(exc).__name__}):[/bold red] {exc}",
        )
        raise typer.Exit(code=_to_posix(ExitCode.RUN_ERROR)) from exc

    # Stage 3: lock verdict BEFORE rendering so presentation issues never mask gate status.
    exit_status = _to_posix(outcome.run.exit_code)
    for warning in outcome.artifacts.warnings:
        safe_console_print(err_console, f"[yellow]{warning}[/yellow]")

    try:
        _render_run(outcome, planned_checks=len(suite.checks))
    except Exception as exc:  # noqa: BLE001 - reporting must never change the verdict
        safe_console_print(
            err_console, f"[yellow]Report rendering failed:[/yellow] {exc}"
        )

    raise typer.Exit(code=exit_status)


if __name__ == "__main__":
    app()
